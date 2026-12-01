import { defineConfig } from "vitepress";

// The site is served from a project page, hence the repository sub-path.
// If the repository is renamed or served from a custom domain, update `base`
// here *and* the default `--base` of scripts/build_site.py.
const base = "/PINA-Applications/";
const repo = "https://github.com/PINA-org/PINA-Applications";

export default defineConfig({
  title: "PINA Applications",
  description: "Advanced, real-world applications built with PINA",
  base,
  cleanUrls: false,
  markdown: {
    math: true,
  },
  themeConfig: {
    nav: [{ text: "GitHub", link: repo }],
    outline: false,
    aside: false,
    editLink: undefined,
    lastUpdated: false,
    docFooter: { prev: false, next: false },
    footer: {
      message: "Released under the MIT License",
      copyright: "PINA contributors",
    },
    socialLinks: [{ icon: "github", link: repo }],
  },
});
