# Upload this project to GitHub

This guide publishes the source code while keeping local uploads, generated indexes, credentials, and installed dependencies out of the repository.

## Before uploading

1. Review the root `.gitignore`. It excludes `data/` (uploaded documents, rendered pages, metadata, and FAISS indexes), local Python environments, frontend dependencies and build output, and local `.env` files.
2. Keep `.env.example` files as templates. Never put API keys, passwords, private document content, or other credentials in source files or example files.
3. Check what Git will include and what it will ignore:

   ```powershell
   git status --short
   git status --short --ignored
   git check-ignore -v data/uploads/example.pdf data/index/pages.faiss .env .venv/pyvenv.cfg frontend/node_modules/
   ```

4. Review the staged file list and diff before committing. Do not upload if a private document, credential, model checkpoint, `.venv/`, `node_modules/`, or generated build directory appears.

The root [`.gitignore.example`](../.gitignore.example) is a documented reference. The active root `.gitignore` is what Git actually applies.

## Create and push a new GitHub repository

Create an empty repository on GitHub if you are publishing from this local Git history. Do not initialize it with a README, license, or `.gitignore`, because that would create a separate history. In PowerShell, from the project root, replace the placeholders with the repository owner and repository name. Only add the remote if one is not already configured:

```powershell
git remote add origin https://github.com/<OWNER>/<REPOSITORY>.git
git remote -v
```

Stage and inspect files before the first commit:

```powershell
git add .
git diff --cached --check
git status --short
git diff --cached --stat
```

Inspect the staged file list and summary. If any private or generated files are staged, unstage them and correct `.gitignore` before proceeding. If this local repository has no commits yet, make the first commit:

```powershell
git commit -m "Initial Smart Vis-RAG project"
```

Push the current branch:

```powershell
git push -u origin HEAD
```

GitHub will request authentication if HTTPS credentials are not already configured. Never put a personal access token in the remote URL or commit it to the project. SSH remotes can be used instead if an SSH key is configured.

## If the GitHub repository already exists

Do not force-push over its history. If it already contains commits, clone that repository and copy the project source into the clone, preserving its `.git` directory and reviewing the resulting changes before committing. Resolve any README, license, or ignore-file conflicts deliberately.

## Verify the upload

After pushing, check the repository page on GitHub and confirm the source and documentation are present, while `data/`, `.venv/`, `frontend/node_modules/`, local `.env` files, and generated build output are absent. Keep backups of private uploads locally; GitHub is not used as storage for this app's uploaded documents.
