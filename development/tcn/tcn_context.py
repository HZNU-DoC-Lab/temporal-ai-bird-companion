"""Portable seed-pairing helper, extracted from the original TCN context."""
from timing_geometry.seeding import child_seed as native_seed

def paired_seed(*args):
    if len(args)==5 and args[1]=='network' and args[3]=='tcn':
        args=(*args[:3],'rate_rnn',args[4])
    return native_seed(*args)
