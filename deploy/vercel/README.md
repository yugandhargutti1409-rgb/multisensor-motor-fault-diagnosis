# MotorLab on Vercel

Deploy this directory as the project root. Static files are in `public/`; Python functions in `api/` perform live ONNX inference using the exported study models. No training runs in production.

The Vercel project `motorlab-diagnosis` is connected to the GitHub repository `yugandhargutti1409-rgb/multisensor-motor-fault-diagnosis`. Its Production Branch is `main` and Root Directory is `deploy/vercel`; pushing to `main` triggers deployment. The live address is https://motorlab-diagnosis.vercel.app.

The 18 bundled examples are derived from held-out Paderborn recordings. See `ATTRIBUTION.md`. Custom Paderborn `.mat` uploads are limited to 2.9 MiB to accommodate the serverless request limit; use the local app for larger recordings. Uploaded files are processed online in temporary storage and discarded after parsing.

Run `scripts/prepare_vercel.py` from the research workspace to regenerate exports. `scripts/verify_vercel.py` compares all 18 examples across four sensor states against the original PyTorch bundle. The initial validation covered 72 cases and 1,080 window decisions with zero decision mismatches and maximum probability error below 0.000001.

This is an experimental laboratory-data demonstrator. Sensor dropout is simulated; scores do not establish reliable uncertainty for industrial maintenance.

Reliability: the catalog is served statically, and assessment requests have a 25-second timeout per attempt and at most two retries for temporary failures. Failed requests never substitute cached diagnostic results. Models and samples are bundled in the function; no Vercel Blob requests are required. Run `node scripts/test_hosted_resilience.cjs` from the workspace for recovery checks. Hosting outages, account suspension, quotas, and client connectivity can still interrupt service; this setup has no zero-downtime guarantee.
