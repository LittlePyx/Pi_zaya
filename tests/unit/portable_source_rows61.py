from __future__ import annotations

import copy
from collections import defaultdict
from kb.source_blocks import load_source_blocks_cached,normalize_match_text


def local_rows(tmp_path, rows):
    """Use the captured literal quotes with newly verified temporary locators."""
    grouped=defaultdict(list)
    for row in rows:grouped[row['source_name']].append(row)
    result=[]
    for name,items in grouped.items():
        path=tmp_path/(name+'.md')
        quotes=list(dict.fromkeys(r['evidence_quote'] for r in items))
        quotes=[q for q in quotes if not any(q!=other and q in other for other in quotes)]
        parts=[]
        for quote in quotes:
            original=next(r for r in items if r['evidence_quote']==quote)
            parts.append('# '+str(original['heading_path'])+'\n\n<!-- kb_page: '+str(original['page_start'])+' -->\n\n'+quote)
        path.write_text('\n\n'.join(parts),encoding='utf8')
        blocks=load_source_blocks_cached(path)
        for row in items:
            block=next(b for b in blocks if normalize_match_text(row['evidence_quote']) in normalize_match_text(b['raw_text']))
            result.append({**copy.deepcopy(row),**{k:block[k] for k in ('block_id','anchor_id','heading_path','page_start','page_end')},'source_path':str(path)})
    return result
