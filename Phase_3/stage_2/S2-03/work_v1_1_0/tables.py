def main():
    comparison=module('comparison',pin(W/'comparison.py'))
    report=module('old_report',base('report.py'))
    data=rows(bound('score','scored.csv'))+rows(base('scored.csv'))
    assert len(data)==93600
    comparison.make(data,report,lambda name,rec:table(W/name,rec))
