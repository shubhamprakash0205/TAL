from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ActivityNetTALDataset, tal_collate_fn
from model import TemporalBoundaryModel


TEMPORAL_LENGTH = 100
BOUNDARY_SCALE = TEMPORAL_LENGTH - 1
DEFAULT_ANNOTATIONS = "files/data/activitynet_1.3_annotations.json"
DEFAULT_FEATURES = "files/data/fix_feat_100"
DEFAULT_CHECKPOINT = "files/results/last.pth"
DEFAULT_OUTPUT = "files/results/predictions/last"


def parse_args():
	parser = argparse.ArgumentParser(
		description="Run inference and validation analysis for the 100-position TAL model."
	)
	parser.add_argument("--annotations", type=str, default=DEFAULT_ANNOTATIONS)
	parser.add_argument("--features", type=str, default=DEFAULT_FEATURES)
	parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
	parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT)
	parser.add_argument("--subset", type=str, default="validation")
	parser.add_argument("--batch-size", type=int, default=16)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--pin-memory", action="store_true")
	parser.add_argument("--normalize-features", action="store_true")
	parser.add_argument("--boundary-threshold", type=float, default=0.05)
	parser.add_argument("--max-boundary-candidates", type=int, default=20)
	parser.add_argument("--max-proposals", type=int, default=200)
	parser.add_argument("--nms-iou", type=float, default=0.5)
	parser.add_argument("--top-k-recall", type=int, nargs="+", default=[10, 50, 100, 200])
	parser.add_argument("--sample-videos", type=int, default=10)
	return parser.parse_args()


def resolve_path(path_string):
	path = Path(path_string).expanduser()
	if path.is_absolute():
		return path
	cwd = Path.cwd()
	if cwd.name == "src":
		cwd = cwd.parent
	return (cwd / path).resolve()


def load_checkpoint(model, checkpoint_path, device):
	try:
		checkpoint = torch.load(
			checkpoint_path,
			map_location=device,
			weights_only=False,
		)
	except TypeError:
		checkpoint = torch.load(checkpoint_path, map_location=device)

	if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
		state_dict = checkpoint["model_state_dict"]
		epoch = checkpoint.get("epoch", "unknown")
		best_val_loss = checkpoint.get("best_val_loss", None)
	else:
		state_dict = checkpoint
		epoch = "unknown"
		best_val_loss = None

	model.load_state_dict(state_dict, strict=True)
	return epoch, best_val_loss


def count_parameters(model):
	return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def masked_smooth_l1(prediction, target, mask):
	mask = mask.to(dtype=prediction.dtype)
	loss = F.smooth_l1_loss(prediction, target, reduction="none")
	return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def calculate_validation_losses(predictions, batch, positive_weight=10.0):
	pos_weight = predictions["start_logits"].new_tensor(float(positive_weight))
	start_bce = F.binary_cross_entropy_with_logits(
		predictions["start_logits"], batch["start_target"], pos_weight=pos_weight
	)
	end_bce = F.binary_cross_entropy_with_logits(
		predictions["end_logits"], batch["end_target"], pos_weight=pos_weight
	)
	boundary_loss = 0.5 * (start_bce + end_bce)

	start_offset = masked_smooth_l1(
		predictions["start_offsets"],
		batch["start_offset_target"],
		batch["start_offset_mask"],
	)
	end_offset = masked_smooth_l1(
		predictions["end_offsets"],
		batch["end_offset_target"],
		batch["end_offset_mask"],
	)
	offset_loss = 0.5 * (start_offset + end_offset)

	return {
		"total": boundary_loss + offset_loss,
		"boundary": boundary_loss,
		"offset": offset_loss,
	}


def local_peak_indices(probabilities, threshold, max_candidates):
	left = torch.cat((probabilities[:1], probabilities[:-1]))
	right = torch.cat((probabilities[1:], probabilities[-1:]))
	is_peak = (probabilities >= left) & (probabilities >= right)
	indices = torch.nonzero(is_peak & (probabilities >= threshold), as_tuple=False).flatten()

	if indices.numel() == 0:
		indices = torch.argmax(probabilities).view(1)

	scores = probabilities[indices]
	keep_count = min(int(max_candidates), int(indices.numel()))
	order = torch.topk(scores, k=keep_count, largest=True).indices
	indices = indices[order]
	return indices


def temporal_iou(segment_a, segment_b):
	intersection = max(0.0, min(segment_a[1], segment_b[1]) - max(segment_a[0], segment_b[0]))
	union = max(segment_a[1], segment_b[1]) - min(segment_a[0], segment_b[0])
	if union <= 0.0:
		return 0.0
	return intersection / union


def temporal_nms(proposals, iou_threshold, max_proposals):
	proposals = sorted(proposals, key=lambda item: item["score"], reverse=True)
	kept = []
	while proposals and len(kept) < max_proposals:
		best = proposals.pop(0)
		kept.append(best)
		proposals = [
			item for item in proposals
			if temporal_iou(best["segment_seconds"], item["segment_seconds"]) <= iou_threshold
		]
	return kept


def decode_video_predictions(
	start_logits,
	end_logits,
	start_offsets,
	end_offsets,
	duration,
	boundary_threshold,
	max_boundary_candidates,
	max_proposals,
	nms_iou,
):
	start_probabilities = torch.sigmoid(start_logits).detach().cpu()
	end_probabilities = torch.sigmoid(end_logits).detach().cpu()
	start_offsets = start_offsets.detach().cpu()
	end_offsets = end_offsets.detach().cpu()

	start_indices = local_peak_indices(
		start_probabilities, boundary_threshold, max_boundary_candidates
	)
	end_indices = local_peak_indices(
		end_probabilities, boundary_threshold, max_boundary_candidates
	)

	start_candidates = []
	for index in start_indices.tolist():
		coordinate = float(np.clip(index + float(start_offsets[index]), 0.0, BOUNDARY_SCALE))
		start_candidates.append((coordinate, float(start_probabilities[index]), index))

	end_candidates = []
	for index in end_indices.tolist():
		coordinate = float(np.clip(index + float(end_offsets[index]), 0.0, BOUNDARY_SCALE))
		end_candidates.append((coordinate, float(end_probabilities[index]), index))

	proposals = []
	for start_coordinate, start_score, start_index in start_candidates:
		for end_coordinate, end_score, end_index in end_candidates:
			if end_coordinate <= start_coordinate:
				continue

			start_seconds = start_coordinate / BOUNDARY_SCALE * duration
			end_seconds = end_coordinate / BOUNDARY_SCALE * duration
			if end_seconds <= start_seconds:
				continue

			score = float(np.sqrt(start_score * end_score))
			proposals.append({
				"start": start_seconds,
				"end": end_seconds,
				"score": score,
				"start_coordinate": start_coordinate,
				"end_coordinate": end_coordinate,
				"start_index": int(start_index),
				"end_index": int(end_index),
				"segment_seconds": [start_seconds, end_seconds],
			})

	return temporal_nms(proposals, nms_iou, max_proposals)


def average_precision_for_threshold(all_predictions, ground_truth, threshold):
	"""Class-agnostic temporal AP with one-to-one GT matching per video."""
	gt_count = sum(len(segments) for segments in ground_truth.values())
	if gt_count == 0:
		return float("nan"), 0

	predictions = []
	for video_id, video_predictions in all_predictions.items():
		for prediction in video_predictions:
			predictions.append((prediction["score"], video_id, prediction["segment_seconds"]))
	predictions.sort(key=lambda item: item[0], reverse=True)

	matched = {video_id: np.zeros(len(segments), dtype=bool) for video_id, segments in ground_truth.items()}
	true_positives = np.zeros(len(predictions), dtype=np.float64)
	false_positives = np.zeros(len(predictions), dtype=np.float64)

	for prediction_index, (_, video_id, predicted_segment) in enumerate(predictions):
		gt_segments = ground_truth.get(video_id, [])
		best_iou = 0.0
		best_gt_index = -1
		for gt_index, gt_segment in enumerate(gt_segments):
			if matched[video_id][gt_index]:
				continue
			iou = temporal_iou(predicted_segment, gt_segment)
			if iou > best_iou:
				best_iou = iou
				best_gt_index = gt_index

		if best_gt_index >= 0 and best_iou >= threshold:
			true_positives[prediction_index] = 1.0
			matched[video_id][best_gt_index] = True
		else:
			false_positives[prediction_index] = 1.0

	if len(predictions) == 0:
		return 0.0, 0

	cumulative_tp = np.cumsum(true_positives)
	cumulative_fp = np.cumsum(false_positives)
	recall = cumulative_tp / max(gt_count, 1)
	precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

	# VOC-style interpolated AP.
	mrec = np.concatenate(([0.0], recall, [1.0]))
	mpre = np.concatenate(([0.0], precision, [0.0]))
	for index in range(len(mpre) - 2, -1, -1):
		mpre[index] = max(mpre[index], mpre[index + 1])
	changes = np.where(mrec[1:] != mrec[:-1])[0]
	ap = np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1])
	return float(ap), len(predictions)


def recall_at_k(all_predictions, ground_truth, k, threshold):
	matched_total = 0
	gt_total = sum(len(segments) for segments in ground_truth.values())
	for video_id, gt_segments in ground_truth.items():
		predictions = sorted(
			all_predictions.get(video_id, []),
			key=lambda item: item["score"],
			reverse=True,
		)[:k]
		used = set()
		for gt_segment in gt_segments:
			best_iou = 0.0
			best_index = -1
			for prediction_index, prediction in enumerate(predictions):
				if prediction_index in used:
					continue
				iou = temporal_iou(prediction["segment_seconds"], gt_segment)
				if iou > best_iou:
					best_iou = iou
					best_index = prediction_index
			if best_index >= 0 and best_iou >= threshold:
				used.add(best_index)
				matched_total += 1
	return matched_total / max(gt_total, 1)


def write_outputs(output_dir, predictions_by_video, metrics, args):
	output_dir.mkdir(parents=True, exist_ok=True)

	json_path = output_dir / "predictions.json"
	serializable = {}
	for video_id, predictions in predictions_by_video.items():
		serializable[video_id] = [
			{
				"segment": prediction["segment_seconds"],
				"score": prediction["score"],
				"start_coordinate": prediction["start_coordinate"],
				"end_coordinate": prediction["end_coordinate"],
				"start_index": prediction["start_index"],
				"end_index": prediction["end_index"],
			}
			for prediction in predictions
		]
	with json_path.open("w", encoding="utf-8") as file:
		json.dump(serializable, file, indent=2)

	csv_path = output_dir / "predictions.csv"
	with csv_path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(["video_id", "start_seconds", "end_seconds", "score", "start_index", "end_index"])
		for video_id, predictions in predictions_by_video.items():
			for prediction in predictions:
				writer.writerow([
					video_id,
					prediction["start"],
					prediction["end"],
					prediction["score"],
					prediction["start_index"],
					prediction["end_index"],
				])

	metrics_path = output_dir / "metrics.json"
	with metrics_path.open("w", encoding="utf-8") as file:
		json.dump(metrics, file, indent=2)

	print(f"[Saved] {json_path}")
	print(f"[Saved] {csv_path}")
	print(f"[Saved] {metrics_path}")


def main():
	args = parse_args()
	annotations_path = resolve_path(args.annotations)
	features_path = resolve_path(args.features)
	checkpoint_path = resolve_path(args.checkpoint)
	output_dir = resolve_path(args.output_dir)

	if not checkpoint_path.is_file():
		raise FileNotFoundError(
			f"Checkpoint not found: {checkpoint_path}. Pass --checkpoint with the path to best.pth."
		)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"[Device] {device}")
	if device.type == "cuda":
		print(f"[GPU] {torch.cuda.get_device_name(0)}")

	dataset = ActivityNetTALDataset(
		annotations_path,
		features_path,
		subset=args.subset,
		normalize_features=args.normalize_features,
	)
	loader_options = {
		"batch_size": args.batch_size,
		"shuffle": False,
		"num_workers": args.num_workers,
		"pin_memory": device.type == "cuda" and args.pin_memory,
		"collate_fn": tal_collate_fn,
	}
	if args.num_workers > 0:
		loader_options["persistent_workers"] = True
		loader_options["prefetch_factor"] = 2
	loader = DataLoader(dataset, **loader_options)

	model = TemporalBoundaryModel().to(device)
	epoch, best_val_loss = load_checkpoint(model, checkpoint_path, device)
	model.eval()

	print(f"[Checkpoint] {checkpoint_path}")
	print(f"[Checkpoint epoch] {epoch}")
	if best_val_loss is not None:
		print(f"[Checkpoint best validation loss] {float(best_val_loss):.6f}")
	print(f"[Trainable parameters] {count_parameters(model):,}")
	print(f"[Videos] {len(dataset)}")

	loss_totals = {"total": 0.0, "boundary": 0.0, "offset": 0.0}
	sample_count = 0
	predictions_by_video = {}
	ground_truth = {}
	video_diagnostics = []

	with torch.inference_mode():
		for batch_index, batch in enumerate(loader):
			features = batch["features"].to(device, non_blocking=True)
			predictions = model(features)
			device_batch = {
				key: value.to(device, non_blocking=True)
				for key, value in batch.items()
				if torch.is_tensor(value)
			}
			losses = calculate_validation_losses(predictions, device_batch)
			batch_size = features.shape[0]
			sample_count += batch_size
			for key in loss_totals:
				loss_totals[key] += float(losses[key]) * batch_size

			for index, video_id in enumerate(batch["video_ids"]):
				duration = float(batch["duration"][index])
				video_predictions = decode_video_predictions(
					predictions["start_logits"][index],
					predictions["end_logits"][index],
					predictions["start_offsets"][index],
					predictions["end_offsets"][index],
					duration,
					args.boundary_threshold,
					args.max_boundary_candidates,
					args.max_proposals,
					args.nms_iou,
				)
				predictions_by_video[video_id] = video_predictions
				gt_segments = batch["segments"][index].cpu().numpy().reshape(-1, 2).tolist()
				ground_truth[video_id] = [[float(start), float(end)] for start, end in gt_segments]

				start_probabilities = torch.sigmoid(predictions["start_logits"][index]).cpu()
				end_probabilities = torch.sigmoid(predictions["end_logits"][index]).cpu()
				start_top = torch.topk(start_probabilities, k=min(10, TEMPORAL_LENGTH)).values.tolist()
				end_top = torch.topk(end_probabilities, k=min(10, TEMPORAL_LENGTH)).values.tolist()
				video_diagnostics.append({
					"video_id": video_id,
					"ground_truth_count": len(gt_segments),
					"prediction_count": len(video_predictions),
					"max_start_probability": float(start_probabilities.max()),
					"max_end_probability": float(end_probabilities.max()),
					"top10_start_probabilities": start_top,
					"top10_end_probabilities": end_top,
				})

			if (batch_index + 1) % 50 == 0 or batch_index + 1 == len(loader):
				print(f"[Inference] batches {batch_index + 1}/{len(loader)}")

	average_losses = {
		key: value / max(sample_count, 1)
		for key, value in loss_totals.items()
	}
	metrics = {
		"subset": args.subset,
		"checkpoint": str(checkpoint_path),
		"checkpoint_epoch": epoch,
		"checkpoint_best_val_loss": best_val_loss,
		"trainable_parameters": count_parameters(model),
		"video_count": len(dataset),
		"ground_truth_segment_count": sum(len(value) for value in ground_truth.values()),
		"prediction_count": sum(len(value) for value in predictions_by_video.values()),
		"validation_losses": average_losses,
		"boundary_threshold": args.boundary_threshold,
		"max_boundary_candidates": args.max_boundary_candidates,
		"max_proposals_per_video": args.max_proposals,
		"nms_iou": args.nms_iou,
		"class_agnostic_temporal_metrics": {},
	}

	for threshold in (0.50, 0.75, 0.95):
		ap, prediction_count = average_precision_for_threshold(
			predictions_by_video, ground_truth, threshold
		)
		metrics["class_agnostic_temporal_metrics"][f"AP@tIoU{threshold:.2f}"] = ap
		for k in args.top_k_recall:
			recall = recall_at_k(predictions_by_video, ground_truth, k, threshold)
			metrics["class_agnostic_temporal_metrics"][f"Recall@{k}_tIoU{threshold:.2f}"] = recall

	print("\n========== VALIDATION ANALYSIS ==========")
	print(f"Validation loss: total={average_losses['total']:.6f} | boundary={average_losses['boundary']:.6f} | offset={average_losses['offset']:.6f}")
	print(f"Ground-truth segments: {metrics['ground_truth_segment_count']:,}")
	print(f"Generated proposals: {metrics['prediction_count']:,}")
	print("Class-agnostic temporal AP (not ActivityNet official class mAP):")
	for threshold in (0.50, 0.75, 0.95):
		key = f"AP@tIoU{threshold:.2f}"
		print(f"  {key}: {metrics['class_agnostic_temporal_metrics'][key]:.4f}")
	print("Recall@K:")
	for k in args.top_k_recall:
		values = [
			metrics["class_agnostic_temporal_metrics"][f"Recall@{k}_tIoU{threshold:.2f}"]
			for threshold in (0.50, 0.75, 0.95)
		]
		print(f"  Recall@{k}: tIoU .50={values[0]:.4f}, .75={values[1]:.4f}, .95={values[2]:.4f}")

	write_outputs(output_dir, predictions_by_video, metrics, args)

	diagnostics_path = output_dir / "video_diagnostics.json"
	with diagnostics_path.open("w", encoding="utf-8") as file:
		json.dump(video_diagnostics[:max(args.sample_videos, 0)], file, indent=2)
	print(f"[Saved] {diagnostics_path} (first {max(args.sample_videos, 0)} videos)")


if __name__ == "__main__":
	main()
