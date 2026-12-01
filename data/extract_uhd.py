import argparse
import io
import os
import re
import shutil
import sys
import zipfile

import psutil
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOLUME_RE = re.compile(r"^(train|test)\.zip\.(\d+)$", re.IGNORECASE)
DATASETS = {"4k": "UHD_4K", "8k": "UHD_8K"}
CHUNK_BYTES_DEFAULT = 1 * 1024 * 1024
VAL_DOWNSCALE = 8
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# LLFormer scripts/extract_subimages_UHD.py crops train images into non-overlapping
# patches before the 128x128 online crop. crop_size [720, 1280] is (height, width).
TRAIN_SUBDIR = "train_sub"
LLFORMER_CROP_H = 720
LLFORMER_CROP_W = 1280
LLFORMER_THRESH = 0


class MemoryLimitExceeded(RuntimeError):
    pass


class SplitVolumeReader(io.RawIOBase):
    """Seekable view over ordered zip parts. Only the active part stays open."""

    def __init__(self, parts):
        self.parts = list(parts)
        self.sizes = [os.path.getsize(path) for path in self.parts]
        self.offsets = []
        total = 0
        for size in self.sizes:
            self.offsets.append(total)
            total += size
        self.total = total
        self.pos = 0
        self._fh = None
        self._idx = None
        self._released = set()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.total + offset
        else:
            raise ValueError("invalid whence")
        if new_pos < 0:
            raise OSError("negative seek")
        self.pos = new_pos
        return self.pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.total - self.pos
        size = min(size, max(0, self.total - self.pos))
        if size <= 0:
            return b""
        chunks = []
        remaining = size
        while remaining > 0 and self.pos < self.total:
            index = self._index_for(self.pos)
            local = self.pos - self.offsets[index]
            handle = self._handle(index)
            handle.seek(local)
            take = min(remaining, self.sizes[index] - local)
            data = handle.read(take)
            if not data:
                break
            self._drop_cache(handle, local, len(data))
            chunks.append(data)
            self.pos += len(data)
            remaining -= len(data)
        return b"".join(chunks)

    def close(self):
        self._close_handle()
        super().close()

    def _index_for(self, pos):
        if pos < 0 or pos > self.total:
            raise OSError("seek out of range")
        if pos == self.total:
            return len(self.sizes) - 1
        low = 0
        high = len(self.offsets) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if self.offsets[mid] <= pos:
                low = mid
            else:
                high = mid - 1
        return low

    def _handle(self, index):
        if index in self._released:
            raise OSError("zip volume %d was already removed" % (index + 1))
        if self._idx == index and self._fh is not None:
            return self._fh
        self._close_handle()
        self._fh = open(self.parts[index], "rb")
        self._idx = index
        return self._fh

    def release_volume(self, index):
        if self._idx == index:
            self._close_handle()
        self._released.add(index)

    def _close_handle(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._idx = None

    @staticmethod
    def _drop_cache(handle, offset, length):
        if not hasattr(os, "posix_fadvise"):
            return
        try:
            os.posix_fadvise(handle.fileno(), offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def cgroup_memory_limit_bytes():
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = open(path, "r").read().strip()
        except OSError:
            continue
        if text and text != "max":
            try:
                return int(text)
            except ValueError:
                continue
    return None


def cgroup_anon_bytes():
    for path in ("/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat"):
        try:
            lines = open(path, "r").read().splitlines()
        except OSError:
            continue
        for line in lines:
            key, _, value = line.partition(" ")
            if key in ("anon", "total_rss"):
                try:
                    return int(value)
                except ValueError:
                    return None
    return None


def guard_memory(process, limit_bytes):
    rss = process.memory_info().rss
    if rss > limit_bytes:
        raise MemoryLimitExceeded(
            "process RSS %.1f MB exceeded the %.1f MB limit"
            % (rss / (1024 * 1024), limit_bytes / (1024 * 1024))
        )


def list_volumes(directory):
    grouped = {}
    try:
        names = os.listdir(directory)
    except OSError as exc:
        raise SystemExit("cannot read %s: %s" % (directory, exc))
    for name in names:
        match = VOLUME_RE.match(name)
        if not match:
            continue
        key = match.group(1).lower()
        grouped.setdefault(key, []).append((int(match.group(2)), os.path.join(directory, name)))
    volumes = {}
    for key, items in grouped.items():
        items.sort(key=lambda item: item[0])
        numbers = [item[0] for item in items]
        expected = list(range(1, len(numbers) + 1))
        if numbers != expected:
            raise SystemExit(
                "incomplete %s volumes in %s: found %s, expected %s"
                % (key, directory, numbers, expected)
            )
        volumes[key] = [item[1] for item in items]
    return volumes


def safe_member_path(root, name):
    relative = name.replace("\\", "/").lstrip("/")
    if not relative or relative.endswith("/"):
        return None
    parts = relative.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SystemExit("refusing unsafe zip member: %s" % name)
    destination = os.path.abspath(os.path.join(root, *parts))
    root_abs = os.path.abspath(root)
    if os.path.commonpath([root_abs, destination]) != root_abs:
        raise SystemExit("refusing zip member outside output directory: %s" % name)
    return destination


def member_ends(members, archive_size):
    ends = []
    for index in range(len(members)):
        if index + 1 < len(members):
            ends.append(members[index + 1].header_offset)
        else:
            ends.append(archive_size)
    return ends


def spans_overlap(spans, start, end):
    for span_start, span_end in spans:
        if span_start < end and span_end > start:
            return True
    return False


def peak_extra_bytes(reader, members, ends, pending_ids):
    """Bytes of free disk required while extracted files and zip volumes overlap."""
    free_delta = 0
    lowest = 0
    remaining = set(pending_ids)
    alive = [True] * len(reader.sizes)
    for index, info in enumerate(members):
        if index in remaining:
            free_delta -= info.file_size
            if free_delta < lowest:
                lowest = free_delta
            remaining.remove(index)
        spans = [(members[item].header_offset, ends[item]) for item in remaining]
        for vol_index, size in enumerate(reader.sizes):
            if not alive[vol_index]:
                continue
            vol_start = reader.offsets[vol_index]
            vol_end = vol_start + size
            if spans_overlap(spans, vol_start, vol_end):
                continue
            free_delta += size
            alive[vol_index] = False
    return -lowest if lowest < 0 else 0


def discard_finished_volumes(reader, part_paths, pending_spans):
    removed = 0
    removed_bytes = 0
    for index, path in enumerate(part_paths):
        if path is None:
            continue
        vol_start = reader.offsets[index]
        vol_end = vol_start + reader.sizes[index]
        if spans_overlap(pending_spans, vol_start, vol_end):
            continue
        reader.release_volume(index)
        os.remove(path)
        part_paths[index] = None
        removed += 1
        removed_bytes += reader.sizes[index]
    return removed, removed_bytes


def remove_volume_directory(volume_dir):
    """Remove an empty Train or Test directory after its zip volumes are gone."""
    volume_dir = os.path.abspath(volume_dir)
    if os.path.basename(volume_dir) not in ("Train", "Test"):
        return None
    if not os.path.isdir(volume_dir):
        return None
    for _dirpath, _dirnames, filenames in os.walk(volume_dir):
        if filenames:
            return None
    shutil.rmtree(volume_dir)
    return volume_dir


def extract_archive(parts, output_dir, process, limit_bytes, chunk_bytes, limit_files, delete_volumes):
    reader = SplitVolumeReader(parts)
    extracted = 0
    skipped = 0
    removed = 0
    removed_bytes = 0
    part_paths = list(parts)
    volume_dir = os.path.dirname(os.path.abspath(parts[0]))
    finished = False
    try:
        with zipfile.ZipFile(reader) as archive:
            members = [info for info in archive.infolist() if not info.is_dir()]
            members.sort(key=lambda info: info.header_offset)
            ends = member_ends(members, reader.total)
            pending = []
            pending_ids = []
            for index, info in enumerate(members):
                destination = safe_member_path(output_dir, info.filename)
                if destination is None:
                    continue
                if os.path.isfile(destination) and os.path.getsize(destination) == info.file_size:
                    skipped += 1
                    continue
                pending.append((index, info, destination))
                pending_ids.append(index)
            if limit_files is not None:
                pending = pending[:limit_files]
                delete_volumes = False
            needed = peak_extra_bytes(reader, members, ends, [item[0] for item in pending])
            if limit_files is not None:
                needed = sum(info.file_size for _index, info, _destination in pending)
            free = shutil.disk_usage(output_dir).free
            if needed > free:
                raise SystemExit(
                    "not enough disk space in %s: need %.1f GB more at the tightest point, %.1f GB free"
                    % (output_dir, needed / (1024 ** 3), free / (1024 ** 3))
                )
            if delete_volumes:
                spans = [(members[item].header_offset, ends[item]) for item in pending_ids]
                count, nbytes = discard_finished_volumes(reader, part_paths, spans)
                removed += count
                removed_bytes += nbytes
            progress = tqdm(pending, desc=os.path.basename(parts[0]), unit="file")
            for index, info, destination in progress:
                guard_memory(process, limit_bytes)
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                temporary = destination + ".part"
                try:
                    with archive.open(info, "r") as source, open(temporary, "wb") as target:
                        while True:
                            guard_memory(process, limit_bytes)
                            block = source.read(chunk_bytes)
                            if not block:
                                break
                            target.write(block)
                    os.replace(temporary, destination)
                except Exception:
                    if os.path.exists(temporary):
                        os.remove(temporary)
                    raise
                if os.path.getsize(destination) != info.file_size:
                    raise SystemExit("extracted size mismatch: %s" % destination)
                extracted += 1
                if delete_volumes:
                    pending_ids.remove(index)
                    spans = [(members[item].header_offset, ends[item]) for item in pending_ids]
                    count, nbytes = discard_finished_volumes(reader, part_paths, spans)
                    removed += count
                    removed_bytes += nbytes
            if delete_volumes and not pending_ids:
                count, nbytes = discard_finished_volumes(reader, part_paths, [])
                removed += count
                removed_bytes += nbytes
                finished = all(path is None for path in part_paths)
    finally:
        reader.close()
    removed_dir = remove_volume_directory(volume_dir) if finished else None
    return extracted, skipped, removed, removed_bytes, removed_dir


def iter_images(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                yield os.path.join(dirpath, name)


def save_resized(image, path, image_format):
    fmt = image_format or "PNG"
    kwargs = {}
    if fmt == "JPEG":
        kwargs["quality"] = 95
    image.save(path, format=fmt, **kwargs)


def build_validation(dataset_dir, process, limit_bytes):
    """Write val/ as an 8x downscaled copy of the extracted test images."""
    source_root = os.path.join(dataset_dir, "test")
    val_root = os.path.join(dataset_dir, "val")
    if not os.path.isdir(source_root):
        print("  validation skipped, test images not found: %s" % source_root)
        return 0, 0
    images = list(iter_images(source_root))
    written = 0
    skipped = 0
    progress = tqdm(images, desc=os.path.basename(dataset_dir) + " val", unit="file")
    for source in progress:
        guard_memory(process, limit_bytes)
        relative = os.path.relpath(source, source_root)
        destination = os.path.join(val_root, relative)
        with Image.open(source) as image:
            width, height = image.size
            target_size = (max(1, width // VAL_DOWNSCALE), max(1, height // VAL_DOWNSCALE))
            if os.path.isfile(destination):
                try:
                    with Image.open(destination) as existing:
                        already = existing.size == target_size
                except OSError:
                    already = False
                if already:
                    skipped += 1
                    continue
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            resized = None
            temporary = destination + ".part"
            try:
                resized = image.resize(target_size, Image.LANCZOS)
                save_resized(resized, temporary, image.format)
                os.replace(temporary, destination)
            except Exception:
                if os.path.exists(temporary):
                    os.remove(temporary)
                raise
            finally:
                if resized is not None:
                    resized.close()
            written += 1
            guard_memory(process, limit_bytes)
    return written, skipped


def crop_origins(length, crop, step, thresh):
    """LLFormer sliding window. A leftover larger than thresh adds an end-aligned patch."""
    if crop <= 0 or step <= 0:
        raise SystemExit("crop and step must be positive")
    if length < crop:
        raise SystemExit("image edge %d is smaller than crop %d" % (length, crop))
    origins = list(range(0, length - crop + 1, step))
    if length - (origins[-1] + crop) > thresh:
        origins.append(length - crop)
    return origins


def patch_name(filename, index):
    stem, ext = os.path.splitext(filename)
    return "%s_s%03d%s" % (stem, index, ext)


def image_names(directory):
    if not os.path.isdir(directory):
        return set()
    return {
        name for name in os.listdir(directory) if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    }


def patch_is_ready(path, size):
    if not os.path.isfile(path):
        return False
    try:
        with Image.open(path) as existing:
            return existing.size == size
    except OSError:
        return False


def save_patch(image, box, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".part"
    patch = image.crop(box)
    try:
        image_format = image.format or "PNG"
        kwargs = {}
        if image_format == "PNG":
            kwargs["compress_level"] = 1
        elif image_format == "JPEG":
            kwargs["quality"] = 95
        patch.save(temporary, format=image_format, **kwargs)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    finally:
        patch.close()


def patch_paths(dest_dir, filename, count):
    return [os.path.join(dest_dir, patch_name(filename, index)) for index in range(1, count + 1)]


def patches_ready(dest_dir, filename, count, size):
    return all(patch_is_ready(path, size) for path in patch_paths(dest_dir, filename, count))


def crop_one_image(path, dest_dir, filename, origins_h, origins_w, crop_h, crop_w, process, limit_bytes):
    expected = (crop_w, crop_h)
    index = 0
    pending = []
    for top in origins_h:
        for left in origins_w:
            index += 1
            destination = os.path.join(dest_dir, patch_name(filename, index))
            if patch_is_ready(destination, expected):
                continue
            pending.append((destination, (left, top, left + crop_w, top + crop_h)))
    skipped = index - len(pending)
    if not pending:
        return 0, skipped
    written = 0
    with Image.open(path) as image:
        image.load()
        for destination, box in pending:
            guard_memory(process, limit_bytes)
            save_patch(image, box, destination)
            written += 1
    return written, skipped


def finish_source_image(path, dest_dir, filename, origins_h, origins_w, crop_h, crop_w, process, limit_bytes):
    """Crop one image, then delete it only after every patch has the expected size."""
    count = len(origins_h) * len(origins_w)
    expected = (crop_w, crop_h)
    if os.path.isfile(path):
        written, skipped = crop_one_image(
            path, dest_dir, filename, origins_h, origins_w, crop_h, crop_w, process, limit_bytes
        )
    else:
        written, skipped = 0, count
    if not patches_ready(dest_dir, filename, count, expected):
        raise SystemExit("patches incomplete, kept original: %s" % path)
    if os.path.isfile(path):
        os.remove(path)
        return written, skipped, 1
    return written, skipped, 0


def largest_file_bytes(directory):
    largest = 0
    for name in image_names(directory):
        try:
            largest = max(largest, os.path.getsize(os.path.join(directory, name)))
        except OSError:
            continue
    return largest


def crop_train_subimages(dataset_dir, process, limit_bytes, crop_h, crop_w, step_h, step_w, thresh):
    """Crop train/high and train/low with the same grid into train_sub/{high,low}.

    Each original is removed after its own patches are complete, so the full
    training set and the patches do not have to fit on disk together.
    """
    high_dir = os.path.join(dataset_dir, "train", "high")
    low_dir = os.path.join(dataset_dir, "train", "low")
    if not os.path.isdir(high_dir) or not os.path.isdir(low_dir):
        raise SystemExit("paired images not found: %s and %s" % (high_dir, low_dir))
    out_high = os.path.join(dataset_dir, TRAIN_SUBDIR, "high")
    out_low = os.path.join(dataset_dir, TRAIN_SUBDIR, "low")
    os.makedirs(out_high, exist_ok=True)
    os.makedirs(out_low, exist_ok=True)
    high_names = image_names(high_dir)
    low_names = image_names(low_dir)
    names = []
    ignored = 0
    for name in sorted(high_names | low_names):
        high_path = os.path.join(high_dir, name)
        low_path = os.path.join(low_dir, name)
        if os.path.isfile(high_path) and os.path.isfile(low_path):
            names.append(name)
            continue
        source = high_path if os.path.isfile(high_path) else low_path
        missing_dir = out_low if os.path.isfile(high_path) else out_high
        with Image.open(source) as image:
            width, height = image.size
        count = len(crop_origins(height, crop_h, step_h, thresh)) * len(
            crop_origins(width, crop_w, step_w, thresh)
        )
        if patches_ready(missing_dir, name, count, (crop_w, crop_h)):
            names.append(name)
        else:
            ignored += 1
    if ignored:
        print("  %d unpaired images ignored" % ignored)
    reserve = 4 * max(largest_file_bytes(high_dir), largest_file_bytes(low_dir))
    free = shutil.disk_usage(dataset_dir).free
    if reserve > free:
        raise SystemExit(
            "not enough disk space in %s: need %.1f GB free to hold one image while its patches are written, %.1f GB free"
            % (dataset_dir, reserve / (1024 ** 3), free / (1024 ** 3))
        )
    written = 0
    skipped = 0
    removed = 0
    progress = tqdm(names, desc=os.path.basename(dataset_dir) + " " + TRAIN_SUBDIR, unit="pair")
    for name in progress:
        high_path = os.path.join(high_dir, name)
        low_path = os.path.join(low_dir, name)
        size_path = high_path if os.path.isfile(high_path) else low_path
        with Image.open(size_path) as image:
            width, height = image.size
        if os.path.isfile(high_path) and os.path.isfile(low_path):
            with Image.open(low_path) as low_image:
                if low_image.size != (width, height):
                    raise SystemExit(
                        "pair size mismatch for %s: high %s, low %s"
                        % (name, (width, height), low_image.size)
                    )
        origins_h = crop_origins(height, crop_h, step_h, thresh)
        origins_w = crop_origins(width, crop_w, step_w, thresh)
        for source_path, dest_dir in ((high_path, out_high), (low_path, out_low)):
            new_files, existing, deleted = finish_source_image(
                source_path,
                dest_dir,
                name,
                origins_h,
                origins_w,
                crop_h,
                crop_w,
                process,
                limit_bytes,
            )
            written += new_files
            skipped += existing
            removed += deleted
        guard_memory(process, limit_bytes)
    return written, skipped, removed


def resolve_jobs(root, dataset, split, missing_ok=False):
    selected = DATASETS.items() if dataset == "all" else [(dataset, DATASETS[dataset])]
    jobs = []
    for key, folder in selected:
        dataset_dir = os.path.join(root, folder)
        if not os.path.isdir(dataset_dir):
            raise SystemExit("dataset directory not found: %s" % dataset_dir)
        split_dirs = []
        if split in ("all", "train"):
            split_dirs.append("Train")
        if split in ("all", "test"):
            split_dirs.append("Test")
        for split_name in split_dirs:
            volume_dir = os.path.join(dataset_dir, split_name)
            if not os.path.isdir(volume_dir):
                if split == "all" or missing_ok:
                    continue
                raise SystemExit("split directory not found: %s" % volume_dir)
            found = list_volumes(volume_dir)
            if not found:
                removed_dir = remove_volume_directory(volume_dir)
                if removed_dir:
                    print("removed empty %s" % removed_dir)
                if split != "all":
                    if missing_ok:
                        continue
                    raise SystemExit("no %s.zip.* volumes in %s" % (split, volume_dir))
                continue
            if split == "all":
                chosen = found.items()
            else:
                chosen = [(split, found.get(split, []))]
            for name, parts in chosen:
                if not parts:
                    raise SystemExit("no %s.zip.* volumes in %s" % (name, volume_dir))
                jobs.append((key, name, parts, dataset_dir))
    return jobs


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Stream-extract split UHD zip volumes and crop UHD train images."
    )
    parser.add_argument(
        "--root",
        default=os.path.join(REPO_ROOT, "datasets"),
        help="directory that contains UHD_4K and UHD_8K",
    )
    parser.add_argument("--dataset", choices=["4k", "8k", "all"], default="all")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument(
        "--max-memory-mb",
        type=int,
        default=8192,
        help="abort if this process RSS exceeds this many MiB (clamped to the free cgroup memory)",
    )
    parser.add_argument(
        "--chunk-mb",
        type=float,
        default=1.0,
        help="decompressed bytes written per read",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="extract at most this many new files from each archive",
    )
    parser.add_argument(
        "--crop-train",
        action="store_true",
        help="crop train/high and train/low into non-overlapping patches under train_sub/",
    )
    parser.add_argument("--crop-height", type=int, default=LLFORMER_CROP_H)
    parser.add_argument("--crop-width", type=int, default=LLFORMER_CROP_W)
    parser.add_argument(
        "--crop-step-height",
        type=int,
        default=None,
        help="vertical stride; default is the crop height (no overlap)",
    )
    parser.add_argument(
        "--crop-step-width",
        type=int,
        default=None,
        help="horizontal stride; default is the crop width (no overlap)",
    )
    parser.add_argument(
        "--crop-thresh",
        type=int,
        default=LLFORMER_THRESH,
        help="drop a trailing partial patch when the leftover is at most this many pixels",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_memory_mb <= 0:
        raise SystemExit("--max-memory-mb must be positive")
    if args.chunk_mb <= 0:
        raise SystemExit("--chunk-mb must be positive")
    if args.crop_train and args.split == "test":
        raise SystemExit("--crop-train reads the train split; use --split train or all")
    step_h = args.crop_height if args.crop_step_height is None else args.crop_step_height
    step_w = args.crop_width if args.crop_step_width is None else args.crop_step_width
    if args.crop_train and (args.crop_height <= 0 or args.crop_width <= 0 or step_h <= 0 or step_w <= 0):
        raise SystemExit("crop size and step must be positive")
    if args.crop_thresh < 0:
        raise SystemExit("--crop-thresh must be non-negative")
    limit_bytes = args.max_memory_mb * 1024 * 1024
    cgroup_limit = cgroup_memory_limit_bytes()
    if cgroup_limit is not None:
        own = psutil.Process().memory_info().rss
        anon = cgroup_anon_bytes()
        others = max(0, (anon or 0) - own)
        reserve = 256 * 1024 * 1024
        cap = max(512 * 1024 * 1024, cgroup_limit - others - reserve)
        if limit_bytes > cap:
            print(
                "clamped RSS limit from %.0f MB to %.0f MB "
                "(cgroup %.0f MB, other processes %.0f MB)"
                % (
                    limit_bytes / (1024 * 1024),
                    cap / (1024 * 1024),
                    cgroup_limit / (1024 * 1024),
                    others / (1024 * 1024),
                )
            )
            limit_bytes = int(cap)
    chunk_bytes = max(64 * 1024, int(args.chunk_mb * 1024 * 1024))
    output_root = os.path.abspath(args.root)
    jobs = resolve_jobs(output_root, args.dataset, args.split, missing_ok=args.crop_train)
    process = psutil.Process()
    validation_dirs = []
    for dataset_key, split_name, parts, dataset_dir in jobs:
        print(
            "extracting UHD_%s %s (%d volumes) -> %s"
            % (dataset_key.upper(), split_name, len(parts), dataset_dir)
        )
        extracted, skipped, removed, removed_bytes, removed_dir = extract_archive(
            parts,
            dataset_dir,
            process,
            limit_bytes,
            chunk_bytes,
            args.limit,
            delete_volumes=True,
        )
        guard_memory(process, limit_bytes)
        print("  wrote %d files, skipped %d existing files" % (extracted, skipped))
        if removed:
            print("  deleted %d zip volumes (%.2f GB)" % (removed, removed_bytes / (1024 ** 3)))
        if removed_dir:
            print("  removed %s" % removed_dir)
        if split_name == "test" and args.limit is None and dataset_dir not in validation_dirs:
            validation_dirs.append(dataset_dir)
    if args.limit is None and args.split in ("all", "test"):
        selected = DATASETS.items() if args.dataset == "all" else [(args.dataset, DATASETS[args.dataset])]
        for _key, folder in selected:
            dataset_dir = os.path.join(output_root, folder)
            if os.path.isdir(os.path.join(dataset_dir, "test")) and dataset_dir not in validation_dirs:
                validation_dirs.append(dataset_dir)
    for dataset_dir in validation_dirs:
        print("building validation set -> %s" % os.path.join(dataset_dir, "val"))
        written, skipped = build_validation(dataset_dir, process, limit_bytes)
        print("  validation wrote %d files, skipped %d existing files" % (written, skipped))
    if args.crop_train:
        selected = DATASETS.items() if args.dataset == "all" else [(args.dataset, DATASETS[args.dataset])]
        for dataset_key, folder in selected:
            dataset_dir = os.path.join(output_root, folder)
            print(
                "cropping UHD_%s train into %dx%d patches (step %dx%d) -> %s"
                % (
                    dataset_key.upper(),
                    args.crop_height,
                    args.crop_width,
                    step_h,
                    step_w,
                    os.path.join(dataset_dir, TRAIN_SUBDIR),
                )
            )
            written, skipped, removed = crop_train_subimages(
                dataset_dir,
                process,
                limit_bytes,
                args.crop_height,
                args.crop_width,
                step_h,
                step_w,
                args.crop_thresh,
            )
            print(
                "  train_sub wrote %d patches, skipped %d existing patches, deleted %d originals"
                % (written, skipped, removed)
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
