"""Generate the API reference pages of mkdocs.

The modules of scdc sit at the root of the repository (flat layout, no package
folder), so they are listed explicitly in ``MODULES``. A new module has to be
added to this list. ``validation.py`` and the backup copies of ``geometry.py``
are left out on purpose.

Inspired by
https://mkdocstrings.github.io/recipes/#automatic-code-reference-pages
"""

from pathlib import Path

import mkdocs_gen_files

MODULES = [
    'run',
    'geometry',
    'core',
    'solver',
    'fast',
    'accel',
    'near_pairs',
    'rectfit',
    'converge',
    'viewer',
    'version',
    'make_example_gds',
]

nav = mkdocs_gen_files.Nav()
doc_src = Path('api_reference')

for module in MODULES:
    doc_path = doc_src / f'{module}.md'

    # The page only contains the mkdocstrings directive.
    with mkdocs_gen_files.open(doc_path, 'w') as fd:
        print(f'::: {module}', file=fd)

    nav[(module,)] = f'{module}.md'
    mkdocs_gen_files.set_edit_path(doc_path, Path('..') / f'{module}.py')

with mkdocs_gen_files.open(doc_src / 'SUMMARY.md', 'w') as nav_file:
    nav_file.writelines(nav.build_literate_nav())
