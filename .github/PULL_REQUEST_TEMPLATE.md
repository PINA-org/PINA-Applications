## Application

<!-- One line: what does this application do, and with which PINA components? -->

## Checklist

- [ ] The application lives in its own `applications/<kebab-case-slug>/` folder
- [ ] `README.md` exists, starts with valid front-matter and follows the
      [template](https://github.com/PINA-org/PINA-Applications/blob/main/CONTRIBUTING.md)
      (overview, problem, method, results, run it)
- [ ] The code runs from a clean environment created from the files in the folder
      (state PINA/Python versions and tested hardware in "Run it")
- [ ] The folder declares its own environment (`requirements.txt`,
      `environment.yml`, …); no repository-level dependencies were added
- [ ] No cross-imports with other applications, no datasets/checkpoints/logs
      committed
- [ ] `python scripts/build_gallery.py` was run and the regenerated
      `gallery.md` and `README.md` are included in the PR
- [ ] The application is advanced (not a tutorial or an API example) and it is
      linked to the relevant publication/dataset when one exists

## Screenshots

<!-- Optional: paste the preview image or a figure showing the results. -->
