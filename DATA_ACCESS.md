# Data access and scope

Zifei He confirms access to self-collected red/infrared PPG, contact force and reference saturation labels, and permission for ECE 532 coursework. This progress review uses only CF-controlled data: nine subjects, 1,620 five-second windows at 250 Hz. The supplied export is the starting point; acquisition outside that export is not reconstructed.

Reference saturation is used for training and offline scoring, never inference-time admission or repair. Values span 95–97%. Exported force–label profiles match across subjects despite the author's confirmation of independent labels. The repeated pattern remains a limitation and is not altered or screened out.

Subject-separated partitions and training-only normalization are verified in replay. On November 30, 2026, the author explicitly confirmed the right to publicly release the original self-collected PPG export, per-window saturation labels and model weights. This supersedes the earlier course-only distribution statement.

The repository source tree contains code, configuration, reports and aggregate outputs. The complete CF reproduction payload, including raw MAT data, derived features, 108 checkpoints and per-window evaluation traces, is distributed through the repository's `progress-review-2026-11-30` release. The thesis and WF-PPG dataset are excluded. This document records the author's explicit public-release authorization.
