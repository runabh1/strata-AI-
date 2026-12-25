Built STRATA-AI: An AI-Assisted Seismic Interpretation Studio
During my internship, I saw how much time geoscientists spend manually screening 2D/3D seismic plates day-to-day picking horizons, tracking faults, and scanning for bright spots before even moving to deeper modeling.
I wanted to cut that first-pass screening time from days to seconds, so I built STRATA-AI:
Multi-Task 2D U-Net (SeismicUNet): Simultaneously segments Faults, Horizons, and DHI (Direct Hydrocarbon Indicator) Bright Spots in a single forward pass.
Format-Agnostic Ingestion: Works on both raw SEG-Y (.sgy/.segy) volumes and exported 2D seismic images (.png/.jpg).
Attribute Profiling: Computes Hilbert-envelope RMS Amplitude Depth Profiles alongside toggleable interpretation overlays.
Validation & Benchmarks:
Trained & validated on Netherlands F3 (North Sea SEG-Y): 90.2% Horizons Dice/F1, 73.8% Faults Dice/F1, 71.0% DHI Dice/F1.
Tested against the published USGS Hosgri Fault Zone profile: detected 11.45% fault density (vs. 2.02% on F3 Netherlands), matching the central fault zone disruption.
Built with FastAPI, PyTorch, segyio, and React (with a Streamlit Cloud edition as well).
