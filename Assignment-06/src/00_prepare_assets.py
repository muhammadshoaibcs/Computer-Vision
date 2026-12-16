"""Download official YOLOv5 v7.0 model and sample images; verify basic formats."""
from pathlib import Path  # Resolve paths independently of current directory.
from urllib.request import urlopen, Request  # Download HTTPS assets.
import hashlib  # Record reproducible file fingerprints.
import json  # Save asset provenance.
import shutil  # Copy response bytes to disk.
import cv2  # Verify image decoding.
import onnxruntime as ort  # Execute the ONNX network on CPU.
import numpy as np  # Construct a smoke-test input.

ROOT = Path(__file__).resolve().parents[1]  # Assignment-06 directory.
ASSETS = {  # Fixed official sources, not third-party model mirrors.
    'models/yolov5n.onnx': 'https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx',
    'images/input/bus.jpg': 'https://raw.githubusercontent.com/ultralytics/yolov5/v7.0/data/images/bus.jpg',
    'images/input/zidane.jpg': 'https://raw.githubusercontent.com/ultralytics/yolov5/v7.0/data/images/zidane.jpg',
}

def convert_fp32(source, destination):
    """Promote half-precision tensors and type declarations to FLOAT."""
    import onnx  # Model editing only; inference uses ONNX Runtime.
    from onnx import TensorProto, numpy_helper
    model = onnx.load(str(source))
    count = 0

    def visit(message):
        nonlocal count
        kind = message.DESCRIPTOR.full_name
        if kind == 'onnx.TensorProto' and message.data_type == TensorProto.FLOAT16:
            # Decode the original half values, then store them as float32.
            tensor = numpy_helper.from_array(numpy_helper.to_array(message).astype(np.float32), name=message.name)
            message.CopyFrom(tensor)
            count += 1
            return
        if kind == 'onnx.TypeProto.Tensor' and message.elem_type == TensorProto.FLOAT16:
            message.elem_type = TensorProto.FLOAT
        if kind == 'onnx.NodeProto' and message.op_type == 'Cast':
            for attribute in message.attribute:
                if attribute.name == 'to' and attribute.i == TensorProto.FLOAT16:
                    attribute.i = TensorProto.FLOAT
        # Traverse nested protobuf messages, including constant attributes.
        for field, value in message.ListFields():
            if field.type == field.TYPE_MESSAGE:
                if field.label == field.LABEL_REPEATED:
                    for child in value:
                        visit(child)
                else:
                    visit(value)

    visit(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(destination))
    print(f'FP32 conversion: {count} tensors promoted; saved {destination.name}')


def prepare():
    records = []  # Store source URLs and SHA-256 hashes.
    for rel, url in ASSETS.items():
        path = ROOT / rel  # Locate the destination.
        path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists.
        if not path.exists():  # Never overwrite an existing asset automatically.
            partial = path.with_suffix(path.suffix + '.part')  # Incomplete download path.
            print(f'Downloading: {url}', flush=True)
            try:
                with urlopen(Request(url, headers={'User-Agent':'CV-Assignment-06'}), timeout=120) as response, partial.open('wb') as target:
                    shutil.copyfileobj(response, target)  # Stream to disk.
                partial.replace(path)  # Rename only after successful transfer.
            except Exception as exc:
                partial.unlink(missing_ok=True)  # Discard incomplete bytes.
                raise RuntimeError(f'Download failed. Download manually from {url} and save as {path}') from exc
        if path.suffix == '.jpg' and cv2.imread(str(path)) is None:  # Validate image decoding.
            raise RuntimeError(f'Invalid image: {path}. Replace it with the original image.')
        records.append({'path':rel,'url':url,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f'Available: {rel} ({path.stat().st_size:,} bytes)')
    # Verify the exact model format and actual CPU forward compatibility.
    source = ROOT / 'models/yolov5n.onnx'
    converted = ROOT / 'models/yolov5n_fp32.onnx'
    convert_fp32(source, converted)  # Preserve the official downloaded file.
    records.append({'path': 'models/yolov5n_fp32.onnx', 'derived_from': 'models/yolov5n.onnx', 'conversion': 'FP16 to FP32', 'bytes': converted.stat().st_size, 'sha256': hashlib.sha256(converted.read_bytes()).hexdigest()})
    session = ort.InferenceSession(str(converted), providers=['CPUExecutionProvider'])  # Load CPU graph.
    input_name = session.get_inputs()[0].name  # Read actual model input name.
    output = session.run(None, {input_name: np.zeros((1,3,640,640), dtype=np.float32)})[0]  # Smoke test.
    if not np.isfinite(output).all():  # Reject invalid numerical predictions.
        raise RuntimeError('Non-finite model output')
    print('ONNX Runtime:', ort.__version__, '; providers:', session.get_providers())
    if output.shape != (1,25200,85):  # Expected legacy YOLOv5 detection head at 640.
        raise RuntimeError(f'Unexpected output shape: {output.shape}; expected (1,25200,85)')
    out = ROOT / 'images/output'  # Keep generated metadata with results.
    out.mkdir(parents=True, exist_ok=True)
    (out/'asset_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print('CPU model smoke test passed; output shape:', output.shape)
    print('Asset preparation complete.')

if __name__ == '__main__':
    prepare()  # Run only when invoked from the command line.
