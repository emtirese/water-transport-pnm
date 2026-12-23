import sys
from step12c_baseline import run_tests,write
from step10e_entry import DEST,PATTERNS

if __name__=="__main__":
    result=run_tests([*PATTERNS,"test_step10e_continuation.py"])
    write(DEST/"regressions.json",result)
    sys.exit(result["exit_code"])

