"""Decode visible-light survey images and their independent measured support."""

from dataclasses import asdict, dataclass, replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .values import InputError, boolean, instant, mapping, member, now_iso, text_value, value_range


MAX_DIMENSION = 1024
MAX_PIXELS = 750000
MAX_UPLOAD = 18 * 1024**2
FORMATS = {"PNG", "TIFF", "JPEG", "WEBP"}
DIRECTIONS = ("north-up", "east-up", "south-up", "west-up", "unrecorded")
CONDITIONS = ("sun", "overcast", "broken cloud", "mist", "unrecorded")


@dataclass(frozen=True)
class Scene:
    name: str
    captured_at: str
    instrument: str
    orientation: str
    sky: str
    tide_m: float | None
    mm_per_pixel: float
    notes: str
    synthetic: bool = False

    @classmethod
    def read(cls, payload, *, name=None, synthetic=False):
        fields = mapping(payload, "Orthophoto metadata")
        stamp = instant(fields.get("captured_at") or now_iso()).isoformat(timespec="seconds")
        raw_tide = fields.get("tide_m")
        tide = None if raw_tide in (None, "") else value_range(raw_tide, "Recorded tide (m)", -20, 40)
        return cls(
            name=text_value(name or fields.get("name", ""), "Capture name", 104),
            captured_at=stamp,
            instrument=text_value(fields.get("instrument", ""), "Camera label", 80, required=False),
            orientation=member(fields.get("orientation", "unrecorded"), DIRECTIONS, "Image orientation"),
            sky=member(fields.get("sky", "unrecorded"), CONDITIONS, "Sky conditions"),
            tide_m=tide,
            mm_per_pixel=value_range(fields.get("mm_per_pixel", 65.0), "Scale in millimetres per pixel", 0.05, 500000),
            notes=text_value(fields.get("notes", ""), "Field notes", 900, required=False),
            synthetic=synthetic,
        )

    def payload(self):
        return asdict(self)


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    valid: np.ndarray
    metadata: Scene

    @property
    def shape(self):
        return self.valid.shape

    def crop(self, rows, columns):
        return Frame(self.rgb[rows, columns], self.valid[rows, columns], self.metadata)

    def with_measurement(self, measurement):
        return replace(self, metadata=measurement)


def validate_dims(width, height):
    if width < 8 or height < 8:
        raise InputError("An orthophoto must be at least 8 × 8 pixels.")
    if width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise InputError("The orthophoto exceeds the supported detector size limit.")


def _bytes(source, label):
    data = source.read(MAX_UPLOAD + 1) if hasattr(source, "read") else source
    if not data or len(data) > MAX_UPLOAD:
        raise InputError(f"Choose a nonempty {label} of at most 18 MiB.")
    return data


def _image(raw, label):
    data = _bytes(raw, label)
    try:
        opened = Image.open(BytesIO(data))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise InputError(f"The {label} cannot be decoded.") from exc
    if opened.format not in FORMATS or getattr(opened, "n_frames", 1) != 1:
        opened.close()
        raise InputError(f"Choose one PNG, TIFF, JPEG or WebP frame for the {label}.")
    validate_dims(*opened.size)
    return opened


def _photo(orthophoto):
    with _image(orthophoto, "colour orthophoto") as raw:
        taken = ImageOps.exif_transpose(raw)
        if taken.mode not in ("RGB", "RGBA", "P", "L", "LA", "CMYK"):
            raise InputError("Use a normal 8-bit colour or grayscale survey image.")
        pixels = np.asarray(taken.convert("RGBA"))
    return np.array(pixels[:, :, :3], dtype=np.uint8), pixels[:, :, 3] == 255


def _support(upload, shape):
    with _image(upload, "support image") as source:
        if source.mode not in ("1", "L") or source.size[::-1] != shape:
            raise InputError("A support mask must be monochrome with the photo dimensions after orientation.")
        values = np.asarray(source.convert("L"))
    return values >= 128


def from_upload(orthophoto, params, support_upload=None):
    metadata = Scene.read(params)
    photo, keep = _photo(orthophoto)
    if support_upload is not None:
        keep &= _support(support_upload, keep.shape)
    if not np.any(keep):
        raise InputError("No original image pixels remain after applying the support mask.")
    return Frame(photo, keep, metadata)


def pack_frame(frame, output):
    np.savez_compressed(output, rgb=np.asarray(frame.rgb, dtype=np.uint8), valid=np.asarray(frame.valid, dtype=bool))


def unpack_frame(input_file, measurement):
    with np.load(input_file, allow_pickle=False) as data:
        if set(data.files) != {"rgb", "valid"}:
            raise OSError("Stored orthophoto data have unexpected planes.")
        photo, valid = data["rgb"], data["valid"]
    if valid.ndim != 2 or photo.shape != (*valid.shape, 3) or photo.dtype != np.uint8 or valid.dtype != bool:
        raise OSError("Stored colour image and detector support do not agree.")
    validate_dims(valid.shape[1], valid.shape[0])
    return Frame(photo, valid, measurement)


def supporting_rect(shape):
    height, width = shape
    return [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
