# Put NeuralWRF on GitHub

You need a free GitHub account. The website is then at `https://YOURNAME.github.io/NeuralWRF/`.

1. On github.com choose **New repository**. Name it `NeuralWRF`, make it **Public** (free website hosting needs that), and add no README or licence.
2. In `colab/NeuralWRF.ipynb`, replace `OWNER/NeuralWRF` with `YOURNAME/NeuralWRF`.
3. On the new repository's page open **Settings, Pages** and set **Source** to **GitHub Actions**.
4. In a terminal, inside the unpacked `NeuralWRF` folder:

   ```bash
   git add -A && git commit -m "Set the Colab address"
   git remote add origin https://github.com/YOURNAME/NeuralWRF.git
   git push -u origin main
   ```

   Without a terminal, use GitHub Desktop: **File, Add local repository**, choose the folder, then **Publish repository** and clear "Keep this code private". Do step 3 after that, then open **Actions, Website, Run workflow**.
5. Open the **Actions** tab. When **Website** shows a green tick, after a minute or two, the site is live. **Tests** takes longer.

Every later push to `main` updates the site. The links to the code, the download and Colab on the site fill themselves in from the address. With your own domain, write `YOURNAME/NeuralWRF` in the `repository` line at the top of `web/index.html`.

## Before you make it public

- **Licence.** There is none yet, so by law others may look but not reuse. To allow reuse, add one on GitHub with **Add file, Create new file, LICENSE**; it offers templates (MIT and Apache 2.0 are common for scientific code). Check first whether IIT Hyderabad or your fellowship has rules on this.
- **Your guides.** If this may become a paper, agree with them when it goes public.
- The commits carry your name and Gmail address, which become public with the repository.
