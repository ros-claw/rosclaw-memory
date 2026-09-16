#!/usr/bin/env python3
"""Build and seal final v1 artifacts; never launch or modify a benchmark policy."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'release/local-closeout-v1'
FREEZE = ROOT / 'ROSCLAW_MEMORY_SCIENTIFIC_FREEZE_V1.json'
RUN = ROOT / 'artifacts/experiments/selective_authority_integrated_full16_v1_attempt5'
ANALYSIS = ROOT / 'reports/final_two_tracks_20260830/integrated_full16_attempt5_final/INTEGRATED_FULL16_ATTEMPT5_FINAL_ANALYSIS.json'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT/'paper/scripts')]
EPOCH = '1789516800'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def emit(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)+'\n')


def run(args, name, cwd=ROOT):
    env = dict(os.environ, SOURCE_DATE_EPOCH=EPOCH, PYTHONHASHSEED='0',
               PYTHONPATH=str(ROOT/'src')+':'+str(ROOT))
    completed = subprocess.run(args, cwd=cwd, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (OUT/(name+'.log')).write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f'{name} failed: {completed.stdout[-5000:]}')
    print(f'PASS {name}', flush=True)


def bindings(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths)) if p.is_file()}


def verify_freeze(public_only=False):
    frozen = load(FREEZE)
    retained_only = set(frozen['retained_locally'])
    missing_private = []
    for group in ('science', 'paper', 'release'):
        for name, expected in frozen[group].items():
            path = ROOT/name
            if not path.is_file() and public_only and name in retained_only:
                missing_private.append(name)
                continue
            if not path.is_file() or sha(path) != expected:
                raise ValueError(f'Frozen binding differs: {name}')
    return {'status': 'PASS_PUBLIC_SUBSET' if missing_private else 'PASS_FULL_FREEZE',
            'unavailable_private_files': len(missing_private), 'freeze_sha256':sha(FREEZE)}


def archive_bytes(paths, extras=None):
    stream=io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode='wb', mtime=0, filename='') as gz:
        with tarfile.open(fileobj=gz, mode='w') as tf:
            for p in sorted(set(paths)):
                if not p.is_file():
                    raise FileNotFoundError(p)
                data=p.read_bytes()
                info=tarfile.TarInfo(str(p.relative_to(ROOT)))
                info.size=len(data); info.mode=0o644; info.mtime=0
                tf.addfile(info,io.BytesIO(data))
            for name,data in sorted((extras or {}).items()):
                info=tarfile.TarInfo(name)
                info.size=len(data); info.mode=0o644; info.mtime=0
                tf.addfile(info,io.BytesIO(data))
    return stream.getvalue()


def seal_archive(name, paths, extras=None):
    first=archive_bytes(paths,extras)
    second=archive_bytes(paths,extras)
    if first != second:
        raise ValueError(f'Archive nondeterminism: {name}')
    path=OUT/name
    # Once the freeze exists, a rebuilt archive must retain identical bytes.
    if FREEZE.exists() and path.exists() and path.read_bytes()!=first:
        raise ValueError(f'Rebuilt archive drift: {name}')
    path.write_bytes(first)
    return {'sha256':sha(path),'size_bytes':len(first),'two_pack_pass':True}


def text_audit():
    main=(ROOT/'paper/main.tex').read_text()
    supp=(ROOT/'paper/supplement.tex').read_text()
    bib=(ROOT/'paper/references.bib').read_text()
    keys=re.findall(r'@\w+\s*\{\s*([^,]+),',bib)
    cites={x.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',main+supp) for x in group.split(',')}
    if len(keys)!=len(set(keys)) or cites-set(keys):
        raise ValueError(f'Citation keys: {cites-set(keys)}')
    if 'and others' in bib:
        raise ValueError('Incomplete reference author list')
    abstract=main.split('\\begin{abstract}')[1].split('\\end{abstract}')[0]
    if any(x in abstract for x in ('137 harms','142 gains','VideoQualP','VsProjection')):
        raise ValueError('Abstract retains excluded detail')
    required=['sec:closest-work','sec:noninterference','chen2026roborouter',
              'huang2026roboharness','li2026roboharness','rathi2026interference',
              'guo2026chameleon']
    if any(x not in main for x in required):
        raise ValueError('Missing closeout discussion')
    if 'PENDING_EXTERNAL_R3' != load(ROOT/'REPRODUCIBILITY_CERTIFICATE.json')['status']:
        raise ValueError('External certificate prematurely advanced')
    for stem in ('main','supplement'):
        log=(ROOT/f'paper/{stem}.log').read_text(errors='replace')
        if re.search(r'Undefined control sequence|LaTeX Error|Citation .+ undefined|Reference .+ undefined|There were undefined|Overfull \\[hv]box',log):
            raise ValueError(f'LaTeX/citation/layout error: {stem}')
    pages=int(re.search(r'Pages:\s+(\d+)',subprocess.check_output(
        ['pdfinfo',str(ROOT/'paper/main.pdf')],text=True)).group(1))
    if pages>18:
        raise ValueError('Main exceeds T-RO initial 18-page limit')
    return {'citation_keys':'PASS','cited_keys':len(cites),'main_pages':pages,
            'latex':'PASS','abstract_scope':'PASS',
            'scope':'Key resolution and compiled logs; literature substance reviewed separately.'}


def build(prepare=False):
    OUT.mkdir(parents=True,exist_ok=True)
    if FREEZE.exists():
        verify_freeze()
    # Policy and scientific protocol bytes must still match the published execution.
    for folder in ('src/rosclaw_memory','configs/robomme'):
        subprocess.run(['git','diff','--exit-code','b37e85b','--',folder],cwd=ROOT,check=True)
    run([sys.executable,'-m','rosclaw_memory.repro.audit_all'],'original-evidence')
    run([sys.executable,'-m','pytest','-q','tests/authority','tests/contracts','tests/repro',
         '--deselect','tests/authority/test_integrated_attempt4_execution_freeze.py::test_attempt4_freeze_is_new_empty_nonresumable_matrix'],
        'frozen-memory-tests')
    import analyze_integrated_full16_final_v1 as analyzer
    analyzer._verify_analysis_freeze()
    rows=[load(p) for p in sorted((RUN/'receipts').rglob('*.json'))]
    derived=analyzer.analyze_rows(rows,load(analyzer.BASELINE)['rows'],load(analyzer.PATTERNLOCK)['branches'])
    if derived!=load(ANALYSIS)['endpoints']:
        raise ValueError('Frozen integrated endpoint reconstruction differs')
    print('PASS all Integrated endpoints recomputed from branch receipts',flush=True)
    for script in ('build_paper_artifacts','stage_integrated_full16_attempt5_final_evidence',
                   'stage_videounmask_authority_qualification_final_evidence','draw_authority_closeout'):
        run([sys.executable,f'paper/scripts/{script}.py'],script)
    compiler=os.environ.get('TECTONIC') or shutil.which('tectonic') or str(ROOT/'.tools/tectonic-0.17.0/tectonic')
    for stem in ('main','supplement'):
        run([compiler,'--keep-logs','--keep-intermediates',stem+'.tex'],stem,ROOT/'paper')
    audit=text_audit()
    # Compact final ledger links to original counts and fully reconstructed endpoints.
    from rosclaw_memory.repro.audit_all import EXPECTED
    claims={'schema_version':'rosclaw_memory.final_claims.v1',
            'supported':{k:{'successes':v[0],'trials':v[1]} for k,v in EXPECTED.items()},
            'integrated':derived,
            'patternlock_r2':{'successes':142,'trials':150,'scope':'same-host'},
            'prospective_video':load(ROOT/'paper/generated/videounmask_authority_qualification_v1/VIDEOUNMASK_AUTHORITY_QUALIFICATION_METRICS.json')['metrics'],
            'second_specialist':'DO_NOT_QUALIFY_SECOND_AUTHORITY_SPECIALIST',
            'unsupported':['official leaderboard rank','organizer-heldout SOTA','real-robot benefit',
                           'formal safety','external reproduction until R3 completes','cross-task general authority'],
            'comparison_scope':'paired historical; not concurrent randomized',
            'projection_scope':'calibration; not equivalence or branch safety'}
    emit(ROOT/'CLAIMS.json',claims)
    package=ROOT/'submission/robomme'
    sources=[RUN/'INTEGRATED_RESULT_ATTEMPT5.json',ANALYSIS,ROOT/'CLAIMS.json',
             ROOT/'artifacts/experiments/videounmask_auto8_authority_v1/QUALIFICATION_RESULT.json',
             ROOT/'artifacts/repro/local_gpu_container_rehearsal_v1/LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json']
    emit(package/'RESULT_MANIFEST.json',{'status':'PREPARED_NOT_SENT','source_bindings':bindings(sources),
         'external_r3':'PENDING_EXTERNAL_R3','organizer_result':None})
    sums=bindings(list(package.glob('*.md'))+[package/'RESULT_MANIFEST.json']+sources)
    (package/'ARTIFACT_SHA256SUMS').write_text(''.join(f'{s}  {p}\n' for p,s in sums.items()))
    science=list((ROOT/'release/evidence-v1').rglob('*'))
    science+=list((ROOT/'src/rosclaw_memory').rglob('*.py'))+list((ROOT/'configs/robomme').glob('*.json'))
    science+=list((ROOT/'assets').rglob('*.json'))
    science+=list((ROOT/'scripts').glob('*.py'))
    science+=list((ROOT/'repro/manifests').glob('*.json'))+list((ROOT/'repro/locks').glob('*.txt'))
    science+=list((ROOT/'artifacts/repro').glob('GPU_REPRO_IMAGE*.json'))
    science+=sources[:-1]+[sources[-1]]
    science+=list((RUN/'receipts').rglob('*.json'))+list((RUN/'branches').rglob('TERMINAL.json'))
    science+=list((RUN/'branches').rglob('CONSUMED.json'))
    science+=list((RUN/'shard-status').rglob('*.json'))+list((RUN/'lane-results').glob('*.json'))
    science+=list((ROOT/'artifacts/evidence').glob('integrated_full16*terminal_failure*.json'))
    video=ROOT/'artifacts/experiments/videounmask_auto8_authority_v1'
    science+=list(video.glob('*.json'))+list((video/'outcomes').rglob('TERMINAL.json'))+list((video/'outcomes').rglob('CONSUMED.json'))
    science=[p for p in science if p.is_file()]
    paper=[ROOT/f'paper/{n}' for n in ('main.tex','supplement.tex','main.pdf','supplement.pdf','references.bib','metadata.tex','Makefile','README.md','SUBMISSION_READINESS.md','TRO_SUBMISSION_CHECKLIST.md')]
    paper+=list((ROOT/'paper/figures').glob('*'))+list((ROOT/'paper/generated').rglob('*.json'))+list((ROOT/'paper/generated').rglob('*.tex'))
    paper+=list((ROOT/'paper/scripts').glob('*.py'))
    release=[ROOT/p for p in ('README.md','CLAIMS.md','CLAIMS.json','LIMITATIONS.md','REPRODUCIBILITY.md','SUBMISSION_READINESS.md','FINAL_CLOSEOUT.md','FUTURE_WORK.md','REVIEWER_STRESS_TEST_FINAL.md','scripts/build_final_closeout.py')]
    release+=list(package.glob('*'))
    release += [ROOT/p for p in ('CITATION.cff','pyproject.toml','Makefile','docs/LIMITATIONS.md','docs/CLAIMS.md','docs/REPRODUCIBILITY.md',
        'REPRODUCIBILITY_CERTIFICATE.json','.github/workflows/final-closeout.yml','tests/repro/test_final_closeout.py')]
    release += list((ROOT/'experiments').rglob('*.md'))+list((ROOT/'repro').glob('R*/*.md'))
    release += list((ROOT/'repro/R3').glob('*.json'))
    tracked=set(subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines())
    public=tracked|set(bindings(release))
    frozen={'schema_version':'rosclaw_memory.scientific_freeze.v1','identity':'ROSCLAW_MEMORY_SCIENTIFIC_FREEZE_V1',
            'scientific_behavior_commit':'b37e85b3884edf24242d86f3617ad2e51ed3ce08',
            'status':'FROZEN','paper_publication':'LOCAL_ONLY','external':'PENDING_EXTERNAL_R3',
            'science':bindings(science),'paper':bindings(paper),'release':bindings(release),
            'retained_locally':sorted((set(bindings(science))|set(bindings(paper))) - public)}
    if prepare:
        print(json.dumps({'status':'PASS_PREPARE_NOT_SEALED','audit':audit,
            'bindings':{k:len(frozen[k]) for k in ('science','paper','release')}},indent=2))
        return
    if FREEZE.exists() and load(FREEZE)!=frozen:
        raise ValueError('Final freeze is immutable; input or output drift')
    # Build all archives before emitting the immutable freeze.
    repro=[ROOT/p for p in ('repro/R3/R3_OPERATOR_README.md','docs/external_validation/R3_PATTERNLOCK_BLIND_OPERATOR_RUNBOOK.md',
         'docs/external_validation/R3_PATTERNLOCK_OPERATOR_ATTESTATION.template.json','scripts/run_patternlock_gpu_container.py',
         'scripts/run_patternlock_gpu_container_r3.py','scripts/validate_patternlock_external_r3.py','scripts/verify_checkpoint.py',
         'assets/checkpoints/patternlock_v1r1.manifest.json','assets/checkpoints/patternlock_v1r1.execution_companion.json',
         'assets/model_manifest.json','artifacts/repro/GPU_REPRO_IMAGE.json','artifacts/repro/GPU_REPRO_IMAGE_EXPORT.json',
         'repro/R3/CHECKPOINT_RETRIEVAL.json')]
    # Reject score/failure disclosure in the new operator guide.
    guide=repro[0].read_text()
    if any(x in guide for x in ('140/150','142/150','93.33','94.67','3/23/35/43')):
        raise ValueError('Operator guide leaks outcomes')
    kit_sums=''.join(f'{s}  {p}\n' for p,s in bindings(repro).items()).encode()
    archives={
        'evidence-v1.tar.gz':seal_archive('evidence-v1.tar.gz',science),
        'paper-submission-v1.tar.gz':seal_archive('paper-submission-v1.tar.gz',paper+release),
        'r3-blind-kit-final.tar.gz':seal_archive('r3-blind-kit-final.tar.gz',repro,{'SHA256SUMS':kit_sums})}
    emit(FREEZE,frozen)
    emit(OUT/'BUILD_RECEIPT.json',{'status':'PASS_LOCAL_BUILD','metrics':'PASS_RECONSTRUCTED',
         'audit':audit,'archives':archives,'freeze_sha256':sha(FREEZE),
         'tests':'PASS; see frozen-memory-tests.log (optional skips and historical prelaunch exclusion explicit)',
         'external':'READY_FOR_EXTERNAL_EXECUTION','journal':'NOT_SUBMITTED',
         'optional_repository_suite':'NOT_RUN_OUTSIDE_FROZEN_MEMORY_SCOPE'})
    (OUT/'SHA256SUMS').write_text(''.join(f'{v["sha256"]}  {k}\n' for k,v in sorted(archives.items())))
    print(json.dumps({'status':'PASS_LOCAL_BUILD','freeze':sha(FREEZE),'archives':archives},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--prepare',action='store_true',help='Verify and build PDFs without sealing the final freeze')
    args=parser.parse_args()
    if args.verify:
        print(json.dumps(verify_freeze(public_only=True),indent=2))
    else:
        build(prepare=args.prepare)
