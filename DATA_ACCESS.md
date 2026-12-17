# Data access and public distribution

Zifei He has access to the self-collected CF-controlled red/infrared PPG, contact-force values and reference saturation labels. The author explicitly authorized public distribution of the original CF MAT export, segment labels and model weights in this repository and its releases.

The current study uses nine participants, 1,620 five-second segments sampled at 250 Hz, and 15 nominal controlled force levels from 0.2 to 3.0 N. The supplied MATLAB export is the raw starting point available for reproduction. It does not reconstruct acquisition before that export. Exported scalar force does not measure within-window variation.

Reference saturation is used for training and offline evaluation, not inference-time release or repair. Its narrow 95–97% range and repeated exported force-label profiles remain limitations. Labels and windows are not changed or screened for publication.

The complete final-release ZIP includes the CF raw export, prepared features, model weights and traces. The thesis, WF-PPG dataset and conversation evidence bundle are excluded. Historical progress-review releases describe earlier models and should not be substituted for the current final-release payload.
