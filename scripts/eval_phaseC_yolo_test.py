from ultralytics import YOLO
import json
out={}
for m,sz in [("yolov8s_1280_s42",1280),("yolo26s_1280_s42",1280),("yolov8s_640_s42",640),("yolo26s_640_s42",640)]:
    r=YOLO(f"runs/{m}/weights/best.pt").val(data="figures/_test.yaml",split="val",imgsz=sz,batch=8,device=0,plots=False,verbose=False,project="/tmp/val1280",name=m,exist_ok=True)
    out[m]=dict(box50=r.box.map50,boxmap=r.box.map,mask50=r.seg.map50,maskmap=r.seg.map,guard_mask=float(r.seg.maps[1]),pore_mask=float(r.seg.maps[2]),guard_box=float(r.box.maps[1]),pore_box=float(r.box.maps[2]))
json.dump(out,open("tables/phaseC_yolo_test_seed42.json","w"),indent=1)
print(json.dumps(out,indent=1))
