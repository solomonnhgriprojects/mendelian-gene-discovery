"""40_parse_omim_api.py - parse the OMIM API JSON downloads into one compact pickle (WORK/omim_api.pkl)."""
import sys, os, glob, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_entries

DATA, WORK = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(DATA, 'omim_api', '*.json')))
E = load_entries(files)
pickle.dump(E, open(os.path.join(WORK, 'omim_api.pkl'), 'wb'))
from collections import Counter
print('files:', len(files), ' entries:', len(E), ' prefixes:', Counter(e['prefix'] for e in E.values()).most_common())
print('entries with molecularGenetics:', sum('molecularGenetics' in e['sections'] for e in E.values()),
      ' allelic variants:', sum(len(e['avs']) for e in E.values()),
      ' references:', sum(len(e['refs']) for e in E.values()))
