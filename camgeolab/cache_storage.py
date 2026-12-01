"""Bounded cache roots, file accounting and conservative cache deletion; no bpy."""
from pathlib import Path
import os,re

FOLDERS={'CALIBRATION':'cache','DEPTH':'scene_cache','MESH':'scene_mesh_cache'}


def inside(path,root):
    return path==root or root in path.parents


def files(parent,category):
    parent=Path(parent).resolve();root=parent/FOLDERS[category]
    if not root.exists() or root.resolve()!=root or not root.is_dir():return
    for directory,dirs,names in os.walk(root,followlinks=False):
        directory=Path(directory)
        dirs[:]=[name for name in dirs if (directory/name).resolve()==directory/name]
        for name in names:
            path=directory/name
            if path.is_symlink() or path.resolve()!=path or not path.is_file():continue
            relative=path.relative_to(root)
            if category=='CALIBRATION':
                eligible=(len(relative.parts)==2 and relative.parts[0] in {'images','fields'}
                          and bool(re.fullmatch(r'[a-f0-9]{64}\.pt(?:\.[a-f0-9]{32}\.tmp)?',name)))
            else:
                eligible=(len(relative.parts)>1 and bool(re.fullmatch(r'[a-f0-9]{64}',relative.parts[0]))
                          and path.suffix.lower() in {'.json','.npz','.png','.exr','.tmp'})
            yield path,eligible


def inspect(parent,scope='ALL',clear=False,protected=(),protected_dirs=(),stop=None):
    parent=Path(parent).resolve()
    protected={Path(p).resolve() for p in protected};protected_dirs=[Path(p).resolve() for p in protected_dirs]
    report={}
    for category in FOLDERS:
        info=dict(bytes=0,files=0,removed_bytes=0,removed_files=0,retained_files=0,errors=[])
        for path,eligible in files(parent,category):
            if stop and stop.is_set():break
            size=0
            try:
                size=path.stat().st_size
                retained=path in protected or any(inside(path,folder) for folder in protected_dirs)
                if clear and scope in {'ALL',category} and eligible and not retained:
                    # Check the resolved absolute destination again immediately before unlink.
                    root=parent/FOLDERS[category]
                    if path.resolve()!=path or not inside(path,root):continue
                    path.unlink();info['removed_bytes']+=size;info['removed_files']+=1
                else:
                    info['bytes']+=size;info['files']+=1
                    if retained or not eligible:info['retained_files']+=1
            except FileNotFoundError:continue
            except OSError as exc:info['errors'].append(str(exc));info['bytes']+=size;info['files']+=1
        report[category]=info
    return report
