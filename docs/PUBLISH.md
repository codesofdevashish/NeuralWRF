# Put NeuralWRF on GitHub

## The quick way: only the website, by dragging files

`python scripts/make_website_folder.py NeuralWRF_website.zip` packs the site and the program it offers for download.

1. Unpack `NeuralWRF_website.zip`.
2. On github.com make a new **public** repository named `NeuralWRF`, with nothing in it.
3. Choose **uploading an existing file**. Open the unpacked folder, select everything inside it, drag it onto the page, and choose **Commit changes**.
4. Open **Settings, Pages**. Under **Branch** choose `main` and `/ (root)`, then **Save**.
5. After a minute or two the site is at `https://YOURNAME.github.io/NeuralWRF/`.

To update it, upload the new files over the old ones.

## The full way: the source code as well

You need a free GitHub account. The website is then at `https://YOURNAME.github.io/NeuralWRF/`.

1. On github.com choose **New repository**. Name it `NeuralWRF`, make it **Public** (free website hosting needs that), and add no README or licence (both are in the folder).
2. Optional, for people you give permission: in `colab/NeuralWRF.ipynb`, replace `OWNER/NeuralWRF` with `YOURNAME/NeuralWRF`.
3. On the new repository's page open **Settings, Pages** and set **Source** to **GitHub Actions**.
4. In a terminal, inside the unpacked `NeuralWRF` folder:

   ```bash
   git add -A && git commit -m "Set the Colab address"
   git remote add origin https://github.com/YOURNAME/NeuralWRF.git
   git push -u origin main
   ```

   Without a terminal, use GitHub Desktop: **File, Add local repository**, choose the folder, then **Publish repository** and clear "Keep this code private". Do step 3 after that, then open **Actions, Website, Run workflow**.
5. Open the **Actions** tab. When **Website** shows a green tick, after a minute or two, the site is live. **Tests** takes longer.

Every later push to `main` updates the site. The link to the code on the site fills itself in from the address. With your own domain, write `YOURNAME/NeuralWRF` in the `repository` line at the top of `web/index.html`.

## Before you make it public

- **Licence.** `LICENSE` says that nobody may use the project without your written permission. Do not pick a licence in GitHub's own menu, which would add a second one. On a public repository GitHub's terms still let other users view the code and fork it inside GitHub. To hide the code, use a private repository; publishing the website from one needs a paid GitHub plan. The website's own files stay readable in any browser either way.
- **The download.** Each time the site is published, the workflow packs the program as `NeuralWRF.zip` and the section "Install it on your computer" offers it. Visitors must tick that they have your written permission. That is a promise, not a lock: a static website cannot check it, and anyone who knows the address can fetch the file. To stop that, delete the step "Pack the program" in `.github/workflows/website.yml` and send the ZIP file yourself.
- **Rights.** Check with IIT Hyderabad and your fellowship whether the institute has a claim to software written during your PhD. If it does, the copyright line must change.
- **Your guides.** If this may become a paper, agree with them when it goes public.
- The commits carry your name and Gmail address, which become public with the repository.
