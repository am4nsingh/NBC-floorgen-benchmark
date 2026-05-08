"""
Checkpoint management for violation detection benchmarks.

Features:
  - Saves state after every plan (automatic recovery on interrupt)
  - Validates checkpoint integrity with dataset fingerprint
  - Auto-resume or manual recovery from any plan index
  - Checkpoint statistics and listing
  - Safe cleanup after completion
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage benchmark checkpoints with validation and recovery."""

    def __init__(self, run_dir: Path):
        """Initialize checkpoint manager for a run directory."""
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def get_checkpoint_path(self, llm_name: str) -> Path:
        """Get checkpoint file path for an LLM."""
        return self.run_dir / f"checkpoint_{llm_name}.json"

    def checkpoint_exists(self, llm_name: str) -> bool:
        """Check if a checkpoint exists for an LLM."""
        return self.get_checkpoint_path(llm_name).exists()

    def save_checkpoint(
        self,
        llm_name: str,
        next_idx: int,
        total_plans: int,
        dataset_fingerprint: str,
        raw_responses: List[Dict],
        detection_scores: List[Dict],
        standard_scores: List[Dict],
    ) -> None:
        """Save checkpoint after each plan evaluation."""
        checkpoint_path = self.get_checkpoint_path(llm_name)
        try:
            checkpoint_data = {
                "llm_name": llm_name,
                "next_idx": next_idx,
                "total": total_plans,
                "dataset_fingerprint": dataset_fingerprint,
                "raw_responses": raw_responses,
                "detection_scores": detection_scores,
                "standard_scores": standard_scores,
                "saved_at": datetime.utcnow().isoformat(),
                "progress_pct": round(100 * next_idx / total_plans, 1),
            }
            with open(checkpoint_path, "w") as f:
                json.dump(checkpoint_data, f, default=str)

            # Log progress every 10 plans
            if next_idx % 10 == 0 or next_idx == total_plans:
                logger.info(
                    "  Checkpoint saved: %s [%d/%d, %.1f%% complete]",
                    llm_name, next_idx, total_plans,
                    100 * next_idx / total_plans,
                )
        except Exception as e:
            logger.warning("Could not save checkpoint for %s: %s", llm_name, e)

    def load_checkpoint(
        self,
        llm_name: str,
        total_plans: int,
        dataset_fingerprint: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint with validation.

        Returns checkpoint data if valid, None otherwise.
        """
        checkpoint_path = self.get_checkpoint_path(llm_name)
        if not checkpoint_path.exists():
            return None

        try:
            with open(checkpoint_path, "r") as f:
                ckpt = json.load(f)

            ckpt_total = ckpt.get("total", 0)
            ckpt_next = ckpt.get("next_idx", 0)
            ckpt_fp = ckpt.get("dataset_fingerprint")
            saved_at = ckpt.get("saved_at", "unknown")
            progress = ckpt.get("progress_pct", 0)

            # Validation checks
            size_ok = (ckpt_total == total_plans and ckpt_next <= total_plans)
            fp_ok = (ckpt_fp == dataset_fingerprint)

            if size_ok and fp_ok:
                logger.info(
                    "✓ Valid checkpoint found for %s (progress: %d/%d, %.1f%% "
                    "complete, saved at %s). Resuming...",
                    llm_name, ckpt_next, total_plans, progress, saved_at,
                )
                return ckpt

            # Invalid checkpoint — provide diagnostics
            if not size_ok:
                logger.warning(
                    "✗ Stale checkpoint for %s: has %d plans, but current run "
                    "has %d plans. Starting fresh.",
                    llm_name, ckpt_total, total_plans,
                )
                return None

            if ckpt_fp is None:
                logger.warning(
                    "✗ Checkpoint for %s has no fingerprint (old format). "
                    "Cannot verify dataset match. Starting fresh.",
                    llm_name,
                )
                return None

            logger.warning(
                "✗ Checkpoint for %s was written against a different dataset "
                "(fingerprint mismatch). Starting fresh.",
                llm_name,
            )
            return None

        except Exception as e:
            logger.warning(
                "✗ Could not load checkpoint for %s: %s. Starting fresh.",
                llm_name, e,
            )
            return None

    def delete_checkpoint(self, llm_name: str) -> None:
        """Delete checkpoint after successful completion."""
        checkpoint_path = self.get_checkpoint_path(llm_name)
        try:
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                logger.info("Deleted checkpoint for %s", llm_name)
        except Exception as e:
            logger.warning("Could not delete checkpoint for %s: %s", llm_name, e)

    def list_checkpoints(self) -> Dict[str, Dict[str, Any]]:
        """List all checkpoints in this run directory with stats."""
        checkpoints = {}
        for ckpt_file in self.run_dir.glob("checkpoint_*.json"):
            try:
                with open(ckpt_file, "r") as f:
                    ckpt = json.load(f)
                llm_name = ckpt.get("llm_name", ckpt_file.stem.replace("checkpoint_", ""))
                checkpoints[llm_name] = {
                    "progress": f"{ckpt.get('next_idx', 0)}/{ckpt.get('total', '?')}",
                    "percentage": f"{ckpt.get('progress_pct', 0):.1f}%",
                    "saved_at": ckpt.get("saved_at", "unknown"),
                    "fingerprint": ckpt.get("dataset_fingerprint", "")[:12] + "...",
                }
            except Exception as e:
                logger.warning(f"Could not read checkpoint {ckpt_file}: {e}")
        return checkpoints

    def cleanup_all_checkpoints(self) -> None:
        """Delete all checkpoints in this run directory."""
        for ckpt_file in self.run_dir.glob("checkpoint_*.json"):
            try:
                ckpt_file.unlink()
                logger.info(f"Deleted checkpoint: {ckpt_file.name}")
            except Exception as e:
                logger.warning(f"Could not delete {ckpt_file}: {e}")

    def recovery_instructions(self, llm_name: str) -> str:
        """Get human-readable recovery instructions if checkpoint exists."""
        checkpoint_path = self.get_checkpoint_path(llm_name)
        if not checkpoint_path.exists():
            return None

        try:
            with open(checkpoint_path, "r") as f:
                ckpt = json.load(f)
            return (
                f"\n✓ Checkpoint found for {llm_name}:\n"
                f"  Progress: {ckpt.get('next_idx', 0)}/{ckpt.get('total', '?')} "
                f"({ckpt.get('progress_pct', 0):.1f}%)\n"
                f"  Last save: {ckpt.get('saved_at', 'unknown')}\n"
                f"\nRun the same command to resume automatically."
            )
        except Exception as e:
            return f"\nCould not read checkpoint: {e}"
