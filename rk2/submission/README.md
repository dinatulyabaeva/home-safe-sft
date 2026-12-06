# RK2 submission

Reassemble the original ZIP before extracting:

```bash
cat rk2_submission.zip.part001 rk2_submission.zip.part002 rk2_submission.zip.part003 > rk2_submission.zip
unzip -t rk2_submission.zip
unzip rk2_submission.zip
```

Windows CMD:

```cmd
copy /b rk2_submission.zip.part001+rk2_submission.zip.part002+rk2_submission.zip.part003 rk2_submission.zip
```

Original ZIP SHA-256:

376d0c5b9543dd6d9871f3f97cbf6924e0d65fd9eb5f7792a1120aa47caaaa1b
