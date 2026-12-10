"""Canonical spellings for the two observed aliases of this remote home only."""

HOME='/hpc_stor03/sjtu_home/jinwei.zhang'
ALIASES=(HOME,'/mnt/cloudstorfs/sjtu_home/jinwei.zhang')
POLICY='remote_home_aliases_v1'


def canonical(value):
    text=str(value)
    for root in ALIASES:
        if text==root or text.startswith(root+'/'):
            return HOME+text[len(root):]
    return text
