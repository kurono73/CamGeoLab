"""Automatic frame quality selection and small in-memory result thumbnails."""
import base64
import numpy as np


def thumbnail(image):
    import cv2
    rgb = (image.permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    scale = min(1, 128/max(w, h))
    rgb = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    return {'thumbnail_size': [rgb.shape[1], rgb.shape[0]],
            'thumbnail_rgb': base64.b64encode(rgb.tobytes()).decode('ascii')}


def select_indices(scores,count,include_endpoints=False):
    if not len(scores):return []
    count=min(max(count,2 if include_endpoints and len(scores)>1 else 1),len(scores))
    if include_endpoints and len(scores)>1:
        selected=[0,len(scores)-1]
        groups=np.array_split(np.arange(1,len(scores)-1),count-2) if count>2 else []
    else:selected=[];groups=np.array_split(np.arange(len(scores)),count)
    for group in groups:
        if len(group):selected.append(max(group.tolist(),key=lambda i:scores[i]))
    return sorted(selected)


def assess(images, metadata, count, include_endpoints=False):
    import cv2
    rows, histograms = [], []
    for image, meta in zip(images, metadata):
        rgb = (image.permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
        small = cv2.resize(rgb, (256, 144), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        brightness = float(gray.mean()/255)
        black = float((gray < 8).mean()) > .98
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        histogram = cv2.calcHist([small], [0, 1], None, [8, 8], [0, 256, 0, 256]).ravel()
        histograms.append(histogram/max(float(histogram.sum()), 1))
        score = np.log1p(sharpness)*max(.1, 1-abs(brightness-.5)*1.5)
        flags = ['Black frame'] if black else []
        if sharpness < 8:
            flags.append('Low detail / blur')
        rows.append({**meta, 'quality_score': float(score*.001 if black else score),
                     'sharpness': sharpness, 'brightness': brightness, 'quality_flags': flags,
                     **thumbnail(image)})
    for i in range(1, len(rows)):
        distance = float(np.abs(histograms[i]-histograms[i-1]).sum()/2)
        if distance > .55:
            for j in (i-1, i):
                rows[j]['quality_score'] *= .45
                if 'Near a possible cut' not in rows[j]['quality_flags']:
                    rows[j]['quality_flags'].append('Near a possible cut')
    return rows,select_indices([row['quality_score'] for row in rows],count,include_endpoints)
