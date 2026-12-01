# Optivolt test repository

This folder uses the latest original interface, with the depot selection patch and restored root Whitechapel CSV.

Before deployment, copy the nine locally trained files from your working project models folder into this folder's models directory: premier_park, victoria and whitechapel, each with .keras, _scalers.npz and _metadata.json. These locally trained files were not supplied in the uploaded archive. Do not copy retraining_backups.

Alternatively run `python retrain_missing_depots.py --depot all --epochs 35` locally in this folder.

Upload the contents of this folder (not the enclosing folder) to a new GitHub repository. Configure Streamlit Cloud to use app.py and the new repository. Configure any required secrets separately; do not commit credentials.

Test forecasts and switching across all nine depots. Missing evaluation metrics remain outstanding.
