from exp008.scripts import queue_l4 as q
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json

def test_queue():
    assert q.delay('503',4)==7200
    assert q.delay('503 Retry-After: 9100',4)==9100
    for err in ['quota 503','412','timeout','401','403','429']:
        assert not q.delay(err,4)
    with TemporaryDirectory() as d:
        clock=[1797815000.0]
        vm=[]
        requests=[]
        def fake(a,timeout=0):
            if a[0]=='sessions': return 0,('exp008-l4' if vm else 'No active sessions found on server.'),''
            if a[0]=='usage': return 0,'Current balance: 120.00 compute units\nUsage rate: 2.73/hr\nActive assignments: '+str(len(vm)),''
            if a[0]=='stop': vm.clear(); return 0,'',''
            assert a[0]=='new'
            requests.append(clock[0])
            if len(requests)==1: return 1,'','HTTP 503'
            vm.append(1)
            raise q.subprocess.TimeoutExpired('new',300)
        with patch.object(q,'ROOT',q.Path(d)),patch.object(q,'cli',fake),patch.object(q.job,'REPO_ROOT',q.Path(d)/'repo'),patch.object(q.job,'CACHE_DIR',q.Path(d)/'cache'),patch.object(q,'backup_and_verify_l4_artifacts'),patch.object(q.time,'time',lambda:clock[0]),patch.object(q.time,'sleep',lambda n:clock.__setitem__(0,clock[0]+n)),patch.object(q.job,'run_l4_stage') as run,patch.object(q.job,'_colab'):
            q.main()
            assert len(requests)==2 and requests[1]-requests[0]==7200 and not vm
            run.assert_called_once()
            assert json.loads((q.ROOT/'state.json').read_text())['phase']=='l4_complete_released'

