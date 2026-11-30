from datetime import date
from io import BytesIO

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

import dicom_io


def make_dicom(z=0.0, instance=1, frames=1, age="045Y", sex="F", pid="NS042",
               spacing=(0.5, 0.5), invert=False, window=True):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.PatientID = pid
    ds.PatientAge = age
    ds.PatientSex = sex
    ds.StudyDate = "20260315"
    ds.InstanceNumber = instance
    ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = list(spacing)
    ds.SliceThickness = 5.0
    ds.Rows, ds.Columns = 64, 48
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1" if invert else "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    if window:
        ds.WindowCenter, ds.WindowWidth = 500, 1000

    pixels = np.zeros((frames, 64, 48), np.uint16)
    pixels[:, 16:48, 12:36] = 800
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.PixelData = (pixels if frames > 1 else pixels[0]).tobytes()

    out = BytesIO()
    pydicom.dcmwrite(out, ds, enforce_file_format=True)
    return out.getvalue()


def test_read_metadata_and_pixels():
    data = make_dicom()
    assert dicom_io.looks_like_dicom(data)
    [s] = dicom_io.read_dicom(data)
    assert (s.patient_id, s.patient_age, s.patient_sex) == ("NS042", 45, "Female")
    assert s.study_date == date(2026, 3, 15)
    assert s.pixel_spacing == (0.5, 0.5)
    assert s.image.size == (48, 64) and s.image.mode == "RGB"
    pixels = np.asarray(s.image)[..., 0]
    assert pixels[30, 20] > 200 and pixels[0, 0] < 10


def test_monochrome1_inverted():
    [s] = dicom_io.read_dicom(make_dicom(invert=True))
    pixels = np.asarray(s.image)[..., 0]
    assert pixels[0, 0] == 255 and pixels[30, 20] < 60


def test_percentile_window_when_missing():
    [s] = dicom_io.read_dicom(make_dicom(window=False))
    pixels = np.asarray(s.image)[..., 0]
    assert pixels.max() == 255 and pixels.min() == 0


def test_multiframe():
    slices = dicom_io.read_dicom(make_dicom(frames=4))
    assert len(slices) == 4
    assert dicom_io.middle_frame(slices).frame == 2
    locations = [dicom_io.slice_location(s) for s in slices]
    assert np.allclose(np.diff(locations), 5.0)     # steps by SliceThickness


def test_sort_and_spacing():
    files = [make_dicom(z=z, instance=i) for i, z in ((3, 6.0), (1, 0.0), (2, 3.0))]
    slices = [dicom_io.read_dicom(f)[0] for f in files]
    ordered = dicom_io.sort_slices(slices)
    assert [s.instance for s in ordered] == [1, 2, 3]
    assert dicom_io.series_spacing_mm(ordered) == pytest.approx(3.0)


def test_grid_pixel_mm():
    [s] = dicom_io.read_dicom(make_dicom(spacing=(0.5, 0.75)))
    row_mm, col_mm = dicom_io.grid_pixel_mm(s)
    assert row_mm == pytest.approx(0.5 * 64 / 224)
    assert col_mm == pytest.approx(0.75 * 48 / 224)


@pytest.mark.parametrize("text, years", [
    ("045Y", 45), ("018M", 1), ("010W", 0), ("", None), ("abc", None), ("200Y", None),
])
def test_parse_age(text, years):
    assert dicom_io.parse_age(text) == years


def test_garbage_raises_value_error():
    with pytest.raises(ValueError):
        dicom_io.read_dicom(b"not a dicom file at all" * 20)
