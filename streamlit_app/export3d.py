"""
export3d.py
-----------
Export NeuroScan reconstructions for 3D printing and other imaging tools.

- Surface meshes as binary STL or Wavefront OBJ.
- Mask volumes as compressed NIfTI-1 (.nii.gz).

Mesh vertices come from volume3d in working-grid units. `scale` converts
them to output units per axis (x, y, z), e.g. millimetres when DICOM
spacing is known.
"""

import gzip
import struct
from io import BytesIO

import numpy as np


def _scaled(mesh, scale):
    return mesh.verts.astype(np.float64) * np.asarray(scale, dtype=np.float64).reshape(1, 3)


def mesh_to_stl(mesh, scale=(1.0, 1.0, 1.0), name="NeuroScan"):
    """Binary STL bytes for a volume3d.Mesh."""
    verts = _scaled(mesh, scale).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    tri = verts[faces]                                   # (m, 3, 3)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)

    record = np.zeros(len(faces), dtype=[
        ("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2"),
    ])
    record["normal"] = normals
    record["v"] = tri

    header = name.encode("ascii", "replace")[:80].ljust(80, b" ")
    return header + struct.pack("<I", len(faces)) + record.tobytes()


def mesh_to_obj(mesh, scale=(1.0, 1.0, 1.0), name="NeuroScan"):
    """Wavefront OBJ text bytes for a volume3d.Mesh."""
    verts = _scaled(mesh, scale)
    out = BytesIO()
    out.write(f"# {name} surface exported by NeuroScan\no {name}\n".encode())
    np.savetxt(out, verts, fmt="v %.4f %.4f %.4f")
    np.savetxt(out, np.asarray(mesh.faces, dtype=np.int64) + 1, fmt="f %d %d %d")
    return out.getvalue()


def stack_to_nifti(stack, voxel_mm=(1.0, 1.0, 1.0)):
    """
    Compressed NIfTI-1 bytes for a (n_slices, rows, cols) mask or image stack.

    voxel_mm is (slice, row, col) spacing. Data is stored as uint8 in
    (col, row, slice) order, the usual NIfTI x/y/z layout.
    """
    import nibabel as nib

    data = np.asarray(stack)
    data = data.astype(np.uint8) if data.dtype == bool else data.astype(np.uint8, copy=False)
    volume = np.transpose(data, (2, 1, 0))               # -> (x=col, y=row, z=slice)

    dz, dy, dx = (float(v) for v in voxel_mm)
    affine = np.diag([dx, dy, dz, 1.0])

    image = nib.Nifti1Image(volume, affine)
    image.header.set_xyzt_units("mm")
    return gzip.compress(image.to_bytes())
