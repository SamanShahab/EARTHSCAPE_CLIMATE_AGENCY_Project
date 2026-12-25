# Deploy on Vercel

1. Import `SamanShahab/EARTHSCAPE_CLIMATE_AGENCY_Project` from GitHub in Vercel. Keep the project root as the Root Directory and let Vercel detect Flask.
2. Add `SECRET_KEY` and `MONGO_URI` under Project Settings > Environment Variables for Production (and Preview if needed). Use a new MongoDB database password; the old one was exposed in source code and must be rotated. Allow Vercel to connect in MongoDB Atlas Network Access.
3. Deploy or redeploy the `main` branch. Vercel detects the Flask app from the root `app.py` and installs `requirements.txt`.
4. Create the first admin from your local project terminal, with `SECRET_KEY` and the production `MONGO_URI` set in that terminal, by running `flask --app app create-admin`. The command securely prompts for the admin password and writes the account to the production database; Vercel does not provide a persistent interactive server shell.

TensorFlow is optional and is excluded from the serverless dependency bundle. The ANN route uses its built-in fallback unless the optional dependency in `requirements-ml.txt` is installed in a compatible non-serverless environment.

Vercel's function filesystem is temporary. Dataset uploads are placed in `/tmp` and may disappear between function instances; the upload request limit is kept below Vercel's default 4.5 MB body limit. Use persistent object storage or MongoDB GridFS before relying on uploads as long-term data.