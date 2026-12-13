"""Pinned public model downloads. No session data is sent to the model host."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter

CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "LumineRecorder"
MODELS = {
    "speech": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", {
        "config.json": "867cf1a0fece1394e01d55e287ba2f09a577c046",
        "model.bin": "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
        "tokenizer.json": "7818adb6de9fa3064d3ff81226fdd675be1f6344",
        "vocabulary.txt": "c9074644d9d1205686f16d411564729461324b75",
    }),
    "vision": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523", {
        "onnx/model_quantized.onnx": "0898a3facfdb27f0a041e57649b4989cfd094e4a0040d6ae75ed69917dfc7328",
        "tokenizer.json": "bc1f77d20440541dd073ebae6f6c401087c7d34e",
    }),
}


def model_path(kind):
    repo, rev, files = MODELS[kind]
    root = CACHE / rev
    for name, digest in files.items():
        path = root / name
        if path.is_file():
            continue
        print("下载模型", repo, name, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        try:
            with requests.Session() as session:
                session.mount("https://", HTTPAdapter(max_retries=2))
                with session.get(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                                 stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as out:
                        for block in response.iter_content(256 * 1024):
                            out.write(block)
            if len(digest) == 40:
                data = tmp.read_bytes()
                actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            else:
                with tmp.open("rb") as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"{name} 校验失败，请重试")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return root


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        for path in pool.map(model_path, MODELS):
            print(path)
