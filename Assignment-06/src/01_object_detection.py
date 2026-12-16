"""Run legacy YOLOv5n ONNX object detection on still images using ONNX Runtime CPU."""
from pathlib import Path  # Path management.
from collections import Counter  # Count detected classes.
import argparse  # User-selected input and thresholds.
import csv  # Save bounding boxes and scores.
import hashlib  # Fingerprint the model and input files.
import json  # Save experiment settings.
import time  # Measure CPU inference latency.
import cv2  # Image I/O, preprocessing, drawing and NMS.
import onnxruntime as ort  # CPU network inference.
import numpy as np  # Numerical calculations.
import matplotlib  # Configure a non-interactive plotting backend.
matplotlib.use('Agg')  # Work with headless OpenCV and no display window.
import matplotlib.pyplot as plt  # Create comparison figures.

ROOT = Path(__file__).resolve().parents[1]  # Assignment directory.
SIZE = 640  # Fixed ONNX input resolution.
CLASSES = ('person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush').split(',')  # COCO class order.


def letterbox(image):
    """Resize with preserved aspect ratio and symmetric padding."""
    h,w = image.shape[:2]  # Original height and width.
    scale = min(SIZE/w,SIZE/h)  # Largest uniform fit inside the square.
    nw,nh = round(w*scale),round(h*scale)  # Integer resized dimensions.
    resized = cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)  # Resize image.
    left,top = (SIZE-nw)//2,(SIZE-nh)//2  # Center the resized content.
    canvas = np.full((SIZE,SIZE,3),114,dtype=np.uint8)  # Standard YOLO gray padding.
    canvas[top:top+nh,left:left+nw] = resized  # Insert resized image.
    return canvas, nw/w, nh/h, left, top  # Exact per-axis scales after rounding.


def decode(raw, shape, mapping, conf=0.25, iou=0.45):
    """Decode [cx,cy,w,h,obj,80 class scores] and apply class-aware NMS."""
    if raw.shape != (1,25200,85):  # Reject incompatible network output formats.
        raise ValueError(f'Expected (1,25200,85), received {raw.shape}')
    h,w = shape[:2]  # Original image dimensions.
    sx,sy,left,top = mapping  # Reverse the letterbox transformation.
    rows = raw[0]  # Remove batch dimension.
    class_ids = np.argmax(rows[:,5:],axis=1)  # Choose most probable class per candidate.
    class_probs = rows[np.arange(len(rows)),5+class_ids]  # Obtain class scores.
    scores = rows[:,4]*class_probs  # Joint detection score = objectness x class probability.
    selected = np.flatnonzero((scores>=conf)&np.isfinite(rows).all(axis=1))  # Filter weak/invalid candidates.
    candidates = []  # Collect clipped boxes in original image coordinates.
    for j in selected:
        cx,cy,bw,bh = map(float,rows[j,:4])  # Model-space center and dimensions.
        x1 = max(0.,min(float(w),(cx-bw/2-left)/sx))  # Map left boundary.
        y1 = max(0.,min(float(h),(cy-bh/2-top)/sy))  # Map top boundary.
        x2 = max(0.,min(float(w),(cx+bw/2-left)/sx))  # Map right boundary.
        y2 = max(0.,min(float(h),(cy+bh/2-top)/sy))  # Map bottom boundary.
        if x2<=x1 or y2<=y1:  # Skip empty clipped boxes.
            continue
        candidates.append({'class_id':int(class_ids[j]),'class':CLASSES[class_ids[j]],'confidence':float(scores[j]),'objectness':float(rows[j,4]),'class_probability':float(class_probs[j]),'x1':x1,'y1':y1,'x2':x2,'y2':y2})
    kept = []  # NMS survivors.
    for cid in sorted({d['class_id'] for d in candidates}):  # Process each class separately.
        group = [d for d in candidates if d['class_id']==cid]  # Do not suppress different classes.
        boxes = [[d['x1'],d['y1'],d['x2']-d['x1'],d['y2']-d['y1']] for d in group]  # NMS expects xywh.
        indices = cv2.dnn.NMSBoxes(boxes,[d['confidence'] for d in group],float(max(0,conf-1e-7)),float(iou))  # Remove duplicate overlaps.
        kept.extend(group[int(k)] for k in np.asarray(indices).reshape(-1))  # Preserve surviving records.
    return sorted(kept,key=lambda d:d['confidence'],reverse=True)  # Highest confidence first.


def draw(image, detections):
    annotated = image.copy()  # Keep original unchanged.
    h,w = image.shape[:2]  # Determine image bounds.
    thickness = max(2,round(min(h,w)/300))  # Readable outlines for different image sizes.
    font = max(.5,min(h,w)/950)  # Scale text to the image size.
    for d in detections:
        cid = d['class_id']  # Stable color per class.
        color = (int((cid*71+60)%180+65),int((cid*41+100)%180+65),int((cid*109+20)%180+65))  # BGR.
        x1,y1,x2,y2 = [int(round(d[k])) for k in ('x1','y1','x2','y2')]  # Integer drawing coordinates.
        x1,x2 = min(x1,w-1),min(x2,w-1)  # Keep rectangle inside canvas.
        y1,y2 = min(y1,h-1),min(y2,h-1)
        cv2.rectangle(annotated,(x1,y1),(x2,y2),color,thickness)  # Bounding box.
        label = f"{d['class']} {d['confidence']:.2f}"  # Display class and score.
        (tw,th),baseline = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,font,1)  # Label dimensions.
        ty = max(th+baseline+4,y1)  # Avoid labels above the image.
        cv2.rectangle(annotated,(x1,ty-th-baseline-4),(min(w-1,x1+tw+6),ty),color,-1)  # Solid label background.
        cv2.putText(annotated,label,(x1+3,ty-baseline-2),cv2.FONT_HERSHEY_SIMPLEX,font,(0,0,0),1,cv2.LINE_AA)  # Label text.
    return annotated  # Return the rendered result.


def write_csv(path, fields, records):
    with path.open('w',newline='') as f:  # Portable CSV newline handling.
        writer = csv.DictWriter(f,fieldnames=fields)  # Fixed schema, even for empty results.
        writer.writeheader()
        writer.writerows(records)


def run(args):
    out = ROOT/'images/output'  # Save all experiment results here.
    out.mkdir(parents=True,exist_ok=True)
    weights = ROOT/'models/yolov5n_fp32.onnx'  # CPU-compatible derivative of official weights.
    if not weights.is_file():
        raise FileNotFoundError('Run src/00_prepare_assets.py first.')
    input_dir = ROOT/'images/input'  # Default image collection.
    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}) if args.image is None else [Path(args.image)]
    if not images:
        raise RuntimeError('No input images; run asset preparation first.')
    if len({p.stem for p in images}) != len(images):
        raise ValueError('Input filenames must have unique stems to prevent output collisions.')
    session = ort.InferenceSession(str(weights), providers=['CPUExecutionProvider'])  # Load network once.
    input_name = session.get_inputs()[0].name  # Resolve actual input tensor name.
    session.run(None, {input_name: np.zeros((1,3,SIZE,SIZE),np.float32)})  # Warm up before timing.
    thresholds = sorted(set([args.conf,.25,.50,.75]))  # Same raw predictions for threshold comparison.
    records,summaries,sweeps,manifest = [],[],[],[]  # Separate output tables.
    for path in images:
        image = cv2.imread(str(path))  # Load BGR image.
        if image is None:
            raise RuntimeError(f'Cannot read {path}')
        manifest.append({'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        padded,sx,sy,left,top = letterbox(image)  # Aspect-ratio-preserving preprocessing.
        blob = cv2.dnn.blobFromImage(padded,1/255.,(SIZE,SIZE),swapRB=True,crop=False)  # BGR->RGB, [0,1], NCHW.
        durations = []  # Measure repeat inference times.
        for _ in range(args.repeats):
            start = time.perf_counter()  # Start timer immediately before forward pass.
            raw = session.run(None, {input_name: blob})[0]  # Predict boxes, objectness and class scores.
            durations.append((time.perf_counter()-start)*1000)  # Milliseconds.
        detections = decode(raw,image.shape,(sx,sy,left,top),args.conf,args.iou)  # Default detections.
        counts = Counter(d['class'] for d in detections)  # Count each detected class.
        annotated = draw(image,detections)  # Overlay predictions.
        if not cv2.imwrite(str(out/f'{path.stem}_detected.jpg'),annotated):
            raise RuntimeError('Unable to save annotated image.')
        fig,axes = plt.subplots(1,2,figsize=(12,7))  # Side-by-side comparison.
        for ax,im,title in zip(axes,[image,annotated],['Original image',f'YOLOv5n: {len(detections)} detections']):
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')  # Display image without axes.
        fig.tight_layout(); fig.savefig(out/f'{path.stem}_comparison.png',dpi=160); plt.close(fig)  # Save and release memory.
        for d in detections:
            records.append({'image':path.name,**d})  # Store full detection details.
        summaries.append({'image':path.name,'width':image.shape[1],'height':image.shape[0],'detections':len(detections),'classes':json.dumps(dict(sorted(counts.items()))),'median_forward_ms':float(np.median(durations)),'mean_confidence':float(np.mean([d['confidence'] for d in detections])) if detections else ''})
        for threshold in thresholds:
            ds = decode(raw,image.shape,(sx,sy,left,top),threshold,args.iou)  # Keep raw network output fixed.
            sweeps.append({'image':path.name,'confidence_threshold':threshold,'detections':len(ds),'mean_confidence':float(np.mean([d['confidence'] for d in ds])) if ds else ''})
        print(f'{path.name}: {len(detections)} detections; {dict(counts)}; median CPU forward={np.median(durations):.2f} ms')
        for d in detections:
            print(f"  {d['class']:15s} confidence={d['confidence']:.4f}, box=({d['x1']:.1f},{d['y1']:.1f},{d['x2']:.1f},{d['y2']:.1f})")
    write_csv(out/'detections.csv',['image','class_id','class','confidence','objectness','class_probability','x1','y1','x2','y2'],records)  # Full bounding boxes.
    write_csv(out/'image_summary.csv',['image','width','height','detections','classes','median_forward_ms','mean_confidence'],summaries)  # Per-image metrics.
    write_csv(out/'threshold_comparison.csv',['image','confidence_threshold','detections','mean_confidence'],sweeps)  # Sensitivity results.
    fig,ax = plt.subplots(figsize=(8,4.5))  # Plot detections versus threshold.
    for path in images:
        rows = [r for r in sweeps if r['image']==path.name]  # Select one image's sweep.
        ax.plot([r['confidence_threshold'] for r in rows],[r['detections'] for r in rows],marker='o',label=path.name)
    ax.set(xlabel='Confidence threshold',ylabel='Retained detections',title='YOLOv5n threshold sensitivity'); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/'threshold_comparison.png',dpi=160); plt.close(fig)
    settings = {'model':'YOLOv5n v7.0 ONNX (FP32 converted)' ,'model_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'inference_backend':'ONNX Runtime CPU','onnxruntime':ort.__version__,'opencv':cv2.__version__,'numpy':np.__version__,'input_size':[SIZE,SIZE],'device':'CPU','confidence':args.conf,'nms_iou':args.iou,'forward_repeats':args.repeats,'input_files':manifest,'total_detections':len(records),'note':'Confidence and counts are not accuracy or mAP; no ground-truth boxes supplied.'}  # Reproducibility record.
    (out/'experiment_settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(f'Saved {len(records)} detection records to {out}')  # Final output location.

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)  # Optional experiment controls.
    parser.add_argument('--image',default=None,help='Single local image; default is all input images')
    parser.add_argument('--conf',type=float,default=.25,help='Detection confidence threshold')
    parser.add_argument('--iou',type=float,default=.45,help='Class-aware NMS IoU threshold')
    parser.add_argument('--repeats',type=int,default=3,help='Forward timing repetitions per image')
    args=parser.parse_args()
    if not (0<args.conf<=1 and 0<=args.iou<=1 and args.repeats>=1):
        parser.error('Require 0 < conf <= 1, 0 <= iou <= 1, and repeats >= 1.')
    run(args)  # Execute experiment.
