"""只为检索图片的外观核验制作传输副本。原始证据、引用和精细解读不变。"""

import base64
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from io import BytesIO

from loguru import logger
from PIL import Image, ImageOps


_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
# 多张图共享上传目标，保留最低可辨分辨率，不能为满足字节数而裁剪或删图。
_TARGET_BYTES = 48 * 1024
_MIN_EDGE = 384
_MAX_PIXELS = 12_000_000
# 只缓存小副本，最多约 8 MiB；每次仍需提交原图，不能通过摘要读取。
_COPIES = OrderedDict()
_COPY_LOCK = Lock()


def _copy_part(part, target):
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return part
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else None
    if not isinstance(url, str) or not url.startswith("data:"):
        return part
    prefix, _, data = url.partition(",")
    mime = prefix[5:].removesuffix(";base64")
    if mime not in _FORMATS or not prefix.endswith(";base64") or len(data) <= target * 4 // 3:
        return part
    try:
        raw = base64.b64decode(data, validate=True)
        cache_key = (sha256(raw).digest(), mime, target)
        with _COPY_LOCK:
            cached = _COPIES.get(cache_key)
            if cached:
                _COPIES.move_to_end(cache_key)
                return {**part, "image_url": {**image, "url": cached}}
        with Image.open(BytesIO(raw), formats=(_FORMATS[mime],)) as source:
            if source.width * source.height > _MAX_PIXELS or source.is_animated:
                return part
            original = ImageOps.exif_transpose(source)
            transparent = "A" in original.getbands() or "transparency" in original.info
            original = original.convert("RGBA" if transparent else "RGB")
            best = None
            previous = None
            for edge in (1024, 768, 640, 512, 448, _MIN_EDGE):
                size = min(edge, max(original.size))
                if size == previous:
                    continue
                previous = size
                scaled = original.copy() if size == max(original.size) else ImageOps.contain(
                    original, (size, size), Image.Resampling.LANCZOS)
                if min(scaled.size) < 16:
                    break
                out = BytesIO()
                if transparent:
                    scaled.save(out, "PNG")
                else:
                    scaled.save(out, "JPEG", quality=82, optimize=True)
                if out.tell() < len(raw) and (best is None or out.tell() < len(best[0])):
                    best = out.getvalue(), scaled.size
                if out.tell() <= target:
                    break
            if best is None:
                return part
            payload, dimensions = best
            logger.info("视觉核验副本 | source_size={} | sent_size={} | source_bytes={} | sent_bytes={}",
                        source.size, dimensions, len(raw), len(payload))
            encoded = base64.b64encode(payload).decode("ascii")
            output = "image/png" if transparent else "image/jpeg"
            preview = f"data:{output};base64,{encoded}"
            if len(preview) <= 65536:
                with _COPY_LOCK:
                    _COPIES[cache_key] = preview
                    _COPIES.move_to_end(cache_key)
                    if len(_COPIES) > 128:
                        _COPIES.popitem(last=False)
            return {**part, "image_url": {**image, "url": preview}}
    except (OSError, ValueError, Image.DecompressionBombError):
        return part


def verification_messages(messages):
    count = sum(1 for message in messages if message.get("role") == "user"
                and isinstance(message.get("content"), list) for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "image_url")
    target = _TARGET_BYTES // max(count, 1)
    return [{**message, "content": [_copy_part(part, target) for part in message["content"]]}
            if message.get("role") == "user" and isinstance(message.get("content"), list) else message
            for message in messages]
