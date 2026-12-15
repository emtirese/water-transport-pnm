"""Save one V2 rendering and provenance without overwriting existing files."""
import json
from pathlib import Path
import numpy as np


def _json(value):
    if isinstance(value,dict):return {str(k):_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_json(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def export_render(image, manifest, image_path, metadata_path):
    from PIL import Image
    image_path=Path(image_path);metadata_path=Path(metadata_path)
    if image_path==metadata_path or image_path.exists() or metadata_path.exists():raise FileExistsError('Render output already exists')
    image_path.parent.mkdir(parents=True,exist_ok=True);metadata_path.parent.mkdir(parents=True,exist_ok=True)
    image_created=False
    metadata_created=False
    try:
        with image_path.open('xb') as f:
            image_created=True
            dpi=manifest.get('figure_dpi')
            options={} if dpi is None else {'dpi':(float(dpi),float(dpi))}
            Image.fromarray(np.asarray(image,dtype=np.uint8)).save(f,format='PNG',**options)
        with metadata_path.open('x',encoding='utf-8') as f:
            metadata_created=True
            json.dump(_json(manifest),f,indent=2,allow_nan=False)
    except Exception:
        # Never delete a path which this call did not create.
        if image_created: image_path.unlink(missing_ok=True)
        if metadata_created: metadata_path.unlink(missing_ok=True)
        raise
    return image_path,metadata_path
