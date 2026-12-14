import json
import os
import numpy as np
from pathlib import Path

CURRENT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(CURRENT_FOLDER,os.pardir,'files/data')
FEATURE_ENCODER_DIR = os.path.join(DATA_FOLDER,'fix_feat_100')
ANNOTATION_FILE = os.path.join(DATA_FOLDER,'activitynet_1.3_annotations.json')
print(DATA_FOLDER)


with open(ANNOTATION_FILE,'r') as f:
	annotation_f = json.load(f)
	print(type(annotation_f),len(annotation_f))
	#database = annotation_f["database"]
	#print(type(database))

for key,value in annotation_f.items():
	#print(f"{key}                   ")
	print(value)
	for annotation in value.get('annotations'):
		start_sec = annotation.get('segment')[0]
		duration = annotation.get('duration_second')
		print(start_sec,duration)
		start_sec = float(np.clip(start_sec, 0.0, duration))
		print(start_sec)
		break
	break

x = 'files/data'
c = Path.cwd()
f = c / ".."
g = f / x
print(c)
print(f)
print(g)
print(g.is_file())
print(g.is_dir())

"""
a = [2.367,5.78,9.4,2.36,2.367]
b = int(np.floor(float(7.89) + 0.5))
print(b)
c = float(7.89)
print(c)

d = set(a)
print(d)


e = [[1,10],[11,23],[43,98]]
f = np.asarray(e)
g = f.reshape(-1,2)
h = (f == g)
print(h)
print(f,f.shape,f.ndim)
print(g,g.shape,g.ndim)

import torch
h = torch.arange(15)
print(h)
i = h[:1]
j = h[-1:-2]
print(i,j)

probs = torch.randint(size=(7,),high= 30, low = 0)

left = torch.cat([probs[:1], probs[:-1]])
right = torch.cat([probs[1:], probs[-1:]])
is_peak = (probs >= left) & (probs >= right)
peak_indices = torch.nonzero(is_peak, as_tuple=False).flatten()

print(probs)
print(left)
print(right)
print(is_peak)
print(peak_indices)


distances = torch.tensor([[3.7,0.3],[0.2,4.2]]) #2,2
f = distances.argmin(dim=1)
g = distances.min(dim=1)
print(g)
print(f)
#i = distances[f]
#print(i)

j = [[13,4,5,67]]
j = torch.tensor(j)

print(j,j.shape,j.ndim)
print(j[0,[2,3]])


x = None is not None
print(x)
metric_keys = (
        "total", "confidence", "offset", "start_confidence",
        "end_confidence", "start_offset", "end_offset",
    )
totals = {key: 0.0 for key in metric_keys}

print(totals)

"""




"""
feature_files = os.listdir(FEATURE_ENCODER_DIR)
print(len(feature_files))
print(type(feature_files[0]))
for f in feature_files[:15]:
	x = os.path.join(FEATURE_ENCODER_DIR,f)
	print(x)
	f = np.load(x)
	print(type(f))
	print(f.shape)

print(annotation_f.get('v_nlkmPF8TBdQ'))
print("Top-level keys:", list(annotation_f.keys())[:10])

print()

video_id = next(iter(annotation_f))
print("\nFirst video ID:", video_id)
print(json.dumps(annotation_f[video_id], indent=2)[:3000])

from collections import Counter


list1 = [dataa['subset'] for dataa in annotation_f.values()]
countt = Counter(list1)
print(countt)

print(f"""


""")
reverse_dict = {str(annotation_f[x]):x for x in annotation_f.keys()}
labels_t = []
oml_list = []

print(type(annotation_f.values()),len(annotation_f.values()))
c = Counter(labels_t)
print(c)
print()		
for l in oml_list:
	print(l,end='\n')	
data = annotation_f	
for video_id, video in data.items():

    if video.get("subset") != "training":
        continue

    for ann in video.get("annotations", []):

        if ann["label"] == "Disc dog":

            start, end = ann["segment"]

            print(
                f"https://www.youtube.com/watch?v={video_id[2:]}"
            )
            print("Video ID:", video_id)
            print("Activity:", ann["label"])
            print("Start:", start)
            print("End:", end)
            print("Duration:", video["duration_second"])
            print("-" * 60)
	
"""	
	
