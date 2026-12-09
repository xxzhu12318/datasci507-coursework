"""Render proposal.md to proposal.pdf (pandoc -> HTML -> headless Chrome).

Journal-style layout is set in style.css: centered figures with the caption below (a wrapped caption
line aligns with the first line), table captions above, first table column left and the rest centered.
Usage: python proposal/render_pdf.py   (needs pandoc and Google Chrome)
"""
import re, subprocess, pathlib

here = pathlib.Path(__file__).resolve().parent
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run(["pandoc", "proposal.md", "-s", "--embed-resources", "--css", "style.css",
                "--resource-path=.", "-o", "proposal.html"], cwd=here, check=True)
subprocess.run([chrome, "--headless=new", "--no-pdf-header-footer",
                "--print-to-pdf=proposal.pdf", "proposal.html"], cwd=here,
               check=True, stderr=subprocess.DEVNULL)
