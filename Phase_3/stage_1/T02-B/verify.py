from run import *
def main():
    if sys.argv[2]=='perm':
        import permutation
        result=permutation.main()
        dump('validation/replay.json',result)
        print(result)
        return result
    need(sys.argv[2]=='tables','stage')
    import checks
    return checks.main()
