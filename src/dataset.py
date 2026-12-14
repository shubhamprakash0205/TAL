from pathlib import Path
import json
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset


class ActivityNetTALDataset(Dataset):
	def __init__(
		self,
		annotation_file,
		feature_dir,
		subset="training",
		normalize_features=False,
		collision_policy="mean",
	):
		self.annotation_file = Path(annotation_file)
		self.feature_dir = Path(feature_dir)
		self.subset = subset
		self.normalize_features = bool(normalize_features)
		self.collision_policy = collision_policy
		self.feature_suffix = ".npy"
		self.expected_length = 100
		self.expected_channels = 400
		
		if collision_policy not in {"mean", "error"}:
			raise ValueError("collision_policy must be 'mean' or 'error'")
		if not self.annotation_file.is_file():
			raise FileNotFoundError(self.annotation_file)
		if not self.feature_dir.is_dir():
			raise NotADirectoryError(self.feature_dir)

		with self.annotation_file.open("r", encoding="utf-8") as f:
			database = json.load(f)

		self.samples = []
		missing_features = []
		total_collisions = 0

		for video_id, video_info in database.items():
			if video_info.get("subset") != self.subset:
				continue

			feature_path = self.feature_dir / f"{video_id}{self.feature_suffix}"
			if not feature_path.is_file():
				missing_features.append(video_id)
				continue

			duration = float(video_info.get("duration_second", 0.0))
			
			segments = []
			for annotation in video_info.get("annotations", []):
				segment = annotation.get("segment")
		
				start_sec = float(segment[0])
				end_sec = float(segment[1])
				start_sec = float(np.clip(start_sec, 0.0, duration))
				end_sec = float(np.clip(end_sec, 0.0, duration))
				
				#Mapping both ends to the 100 feature position coordinate system [0,99].
				scale = self.expected_length - 1
				start_coord = (start_sec / duration) * scale
				end_coord = (end_sec / duration) * scale
				segments.append([start_coord, end_coord])
	
			# ActivityNet annotations are expected to be non-overlapping for
			# this ordered-boundary pairing design. Sort defensively.
			segments.sort(key=lambda pair: (pair[0], pair[1]))
	
			start_indices = [self._nearest_index(seg[0]) for seg in segments]
			end_indices = [self._nearest_index(seg[1]) for seg in segments]
			total_collisions += self._count_duplicates(start_indices)
			total_collisions += self._count_duplicates(end_indices)
	
			self.samples.append({
				"video_id": video_id,
				"feature_path": feature_path,
				"duration": duration,
				"segments": segments,
			})

		if missing_features:
			print(
	 			f"[Dataset] Skipped {len(missing_features)} videos without "
				f"features. IDs are : {missing_features[:len(missing_features)]}"
				)
		
		if total_collisions:
			message = (
				f"[Dataset] Found {total_collisions} same-type boundary-index "
				"collisions. One offset per position cannot represent multiple "
				"different offsets; the default 'mean' policy averages them."
				)
			if self.collision_policy == "error":
				raise ValueError(message)
			else:
				warnings.warn(message)

		print(
			f"[Dataset] subset={self.subset} | Dataset Loaded | videos={len(self.samples)} | ")

	def _nearest_index(self, coordinate):
		index = int(np.floor(float(coordinate) + 0.5))
		return int(np.clip(index, 0, self.expected_length - 1))

	@staticmethod
	def _count_duplicates(indices):
		return len(indices) - len(set(indices))

	def __len__(self):
		return len(self.samples)

	def _make_targets(self, coordinates):
		"""Return exact binary target, sparse offset target, and offset mask."""
		length = self.expected_length
		confidence = np.zeros(length, dtype=np.float32)
		offset_sum = np.zeros(length, dtype=np.float32)
		offset_count = np.zeros(length, dtype=np.float32)
	
		for coordinate in coordinates:
			coordinate = float(np.clip(coordinate, 0.0, float(length - 1)))
			index = self._nearest_index(coordinate)
			confidence[index] = 1.0
			offset_sum[index] += coordinate - index
			offset_count[index] += 1.0
		offset_target = np.zeros(length, dtype=np.float32)
		mask = offset_count > 0
		offset_target[mask] = offset_sum[mask] / offset_count[mask]
		return confidence, offset_target, mask.astype(np.float32)

	def __getitem__(self, index):
		sample = self.samples[index]
		features = np.load(sample["feature_path"]).astype(np.float32)
		expected_shape = (self.expected_length, self.expected_channels)
		if features.shape != expected_shape:
			raise ValueError(f"{sample['video_id']}: expected feature shape {expected_shape}, got {features.shape}")
		if not np.isfinite(features).all():
			raise ValueError(f"{sample['video_id']}: feature file contains NaN/Inf")
		if self.normalize_features:
			mean = features.mean(axis=0, keepdims=True)
			std = features.std(axis=0, keepdims=True)
			features = (features - mean) / np.maximum(std, 1e-6)
		segments = np.asarray(sample["segments"], dtype=np.float32).reshape(-1, 2)
		starts = segments[:, 0].tolist() if len(segments) else []
		ends = segments[:, 1].tolist() if len(segments) else []

		start_target, start_offset, start_mask = self._make_targets(starts)
		end_target, end_offset, end_mask = self._make_targets(ends)

		return {
			"video_id": sample["video_id"],
			"features": torch.from_numpy(features),
			"start_target": torch.from_numpy(start_target),
			"end_target": torch.from_numpy(end_target),
			"start_offset_target": torch.from_numpy(start_offset),
			"end_offset_target": torch.from_numpy(end_offset),
			"start_offset_mask": torch.from_numpy(start_mask),
			"end_offset_mask": torch.from_numpy(end_mask),
			"segments": torch.from_numpy(segments),
			"start_coordinates": torch.tensor(starts, dtype=torch.float32),
			"end_coordinates": torch.tensor(ends, dtype=torch.float32),
			"duration": torch.tensor(sample["duration"], dtype=torch.float32),
			}


def tal_collate_fn(batch):
	"""Stack fixed-size tensors; retain variable-length GT annotations as lists."""
	fixed_keys = (
		"features",
		"start_target",
		"end_target",
		"start_offset_target",
		"end_offset_target",
		"start_offset_mask",
		"end_offset_mask",
		"duration",
		)
	result = {
		key: torch.stack([item[key] for item in batch], dim=0)
		for key in fixed_keys
		}
	result.update({
		"video_ids": [item["video_id"] for item in batch],
		"segments": [item["segments"] for item in batch],
		"start_coordinates": [item["start_coordinates"] for item in batch],
		"end_coordinates": [item["end_coordinates"] for item in batch],
		})
	return result
