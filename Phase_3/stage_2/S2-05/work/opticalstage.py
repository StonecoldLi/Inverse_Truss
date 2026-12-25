def main():
    code('optical.py')
    result=calibrate(obj('config.json')['order'])
    assert len(result)==6 and all(x['cal_n']==9999 and x['rank']==9500 for x in result)
    table('optical_cuts.csv',result)
