from pathlib import Path


def tex(text):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
                    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    text = str(text).replace('→', ' -> ').replace('–', '-').replace('—', '-')
    return ''.join(replacements.get(c, c) for c in text)


def excerpt(text, limit=150):
    """Escape excerpts and wrap long code tokens; never edit saved outputs."""
    value = ' '.join(text.split())
    words = [r'\allowbreak{}'.join(tex(word[i:i+20]) for i in range(0, len(word), 20))
             for word in value[:limit].split()]
    return ' '.join(words) + (' [excerpt]' if len(value) > limit else '')


def role_body(role, record):
    output = record.get('roles', {}).get(role)
    if output is None:
        if record.get('failure_stage') == f'generating_{role}':
            return 'Interrupted: no output returned.'
        return ('Not reached: no output recorded.' if record['status'] == 'interrupted'
                else 'Pending: no output recorded.')
    label = 'Fixture excerpt' if record.get('kind') == 'integration_test' else 'Recorded excerpt'
    finish = output.get('finish_reason', 'unknown')
    note = ('Incomplete: output token limit reached.' if finish == 'length'
            else 'Finish: ' + finish + '.')
    return tex(note) + r'\\[2pt]\emph{' + label + r':} ' + excerpt(output['text'])


def diagram(record, title):
    evaluation = record.get('evaluation', {})
    cases = evaluation.get('supplied_cases', [])
    supplied = (f'{len(cases)} case records; {len({c["input"].strip() for c in cases})} distinct inputs.'
                if cases else 'Public example and supplied reference-tester inputs. Evaluation pending.')
    execution = ('Execution recorded. Outcomes remain separate for supplied and generated inputs.'
                 if evaluation else 'Pending execution. Run generated Python with bounded resources.')
    prediction = ('Predictions checked separately; never used as ground truth.' if evaluation else
                  'Pending predictions. Check proposed outputs independently; never ground truth.')
    parts = [
        r'\begin{figure}[htbp]', r'\centering',
        r'\begin{tikzpicture}[',
        r'box/.style={draw=blue!55!black,fill=blue!3,rounded corners,align=left,',
        r'inner sep=5pt,font=\footnotesize},',
        r'role/.style={box,text width=.245\linewidth,minimum height=37mm},',
        r'check/.style={box,draw=teal!65!black,fill=teal!4,text width=.245\linewidth,minimum height=26mm},',
        r'flow/.style={-{Stealth[length=1.7mm]},thick,draw=blue!55!black},',
        r'context/.style={flow,dashed,draw=gray!75},',
        r'lab/.style={font=\scriptsize,fill=white,inner sep=1pt,align=center}]',
        r'\node[box,text width=.90\linewidth] (problem) {\textbf{Original problem + public examples}\\',
        r'1103/A: Grid game. Place each tile on a 4-by-4 board without overlap. ',
        r'Public input: \texttt{010}. Public output: \texttt{(1,1), (1,2), (1,4)}.\\',
        r'\emph{The full original statement and public examples are supplied to every role.}};',
        r'\node[role,below=12mm of problem] (programmer) {\textbf{Programmer}\\[3pt]' + role_body('programmer', record) + '};',
        r'\node[role,left=8mm of programmer] (planner) {\textbf{Planner}\\[3pt]' + role_body('planner', record) + '};',
        r'\node[role,right=8mm of programmer] (tester) {\textbf{Tester}\\[3pt]' + role_body('tester', record) + '};',
        r'\coordinate (contextbus) at ($(problem.south)+(0,-5mm)$);',
        r'\draw[context] (problem.south) -- (programmer.north);',
        r'\draw[context] (contextbus) -| (planner.north);',
        r'\draw[context] (contextbus) -| (tester.north);',
        r'\draw[flow] (planner.east) -- node[lab,above]{plan} (programmer.west);',
        r'\draw[flow] (programmer.east) -- node[lab,above]{code} (tester.west);',
        r'\node[check,below=19mm of programmer] (execute) {\textbf{Isolated evaluator}\\' + tex(execution) + '};',
        r'\node[check,left=8mm of execute] (supplied) {\textbf{Supplied evaluation inputs}\\' + tex(supplied) + '};',
        r'\node[check,right=8mm of execute] (predict) {\textbf{Prediction checker}\\' + tex(prediction) + '};',
        r'\draw[flow] (programmer.south) -- node[lab,left]{program} (execute.north);',
        r'\draw[flow] (supplied.east) -- node[lab,above]{inputs} (execute.west);',
        r'\draw[flow] (tester.south) -- node[lab,right]{test inputs +\\predicted outputs} (predict.north);',
        r'\draw[flow] (tester.south west) -- node[lab,left]{generated\\inputs} (execute.north east);',
        r'\end{tikzpicture}',
        r'\caption{' + tex(title) + '. Dashed arrows supply original context; solid arrows pass generated '
        'artifacts or evaluation inputs. Program outputs are checked by grid simulation. '
        'Supplied cases and Tester cases remain separate; no evaluation feedback triggers a repair.}',
        r'\end{figure}',
    ]
    return '\n'.join(parts)


def outcome(record):
    fixture = record.get('kind') == 'integration_test'
    evaluation = record.get('evaluation', {})
    cases = evaluation.get('supplied_cases', [])
    parts = ['Software fixture only. No model was loaded; these checks establish software behavior, '
             'not model performance.'] if fixture else []
    if not cases:
        parts.append('No program evaluation is recorded. Model outputs and research results remain pending.'
                     if not fixture else 'No program evaluation is recorded in this fixture.')
    else:
        passed = sum(c['candidate']['status'] == 'passed' for c in cases)
        infrastructure = sum(c['candidate']['status'] == 'infrastructure_failure' for c in cases)
        unique = len({c['input'].strip() for c in cases})
        parts.append(f'The {"fixture" if fixture else "generated"} program passed {passed} of '
                     f'{len(cases)} supplied case records ({unique} distinct inputs); '
                     f'{infrastructure} infrastructure failures were recorded separately. '
                     'The full official test suite was not supplied. This is not a benchmark accuracy result.')
    if evaluation:
        parts.append('Tester output parsing: ' + evaluation.get('tester_parse', 'not recorded') + '.')
    generated = evaluation.get('generated_cases', [])
    if generated:
        valid = [c for c in generated if c['prediction_check']['status'] != 'invalid_test_input']
        predictions = sum(c['prediction_check']['status'] == 'passed' for c in valid)
        programs = sum(c['candidate']['status'] == 'passed' for c in valid)
        parts.append(f'The Tester proposed {len(valid)} valid inputs and {len(generated)-len(valid)} invalid '
                     f'inputs. On the valid inputs, {predictions} predicted outputs and {programs} '
                     'program outputs passed independent checks. Invalid inputs were excluded from execution.')
    errors = [c['candidate'] for c in cases if c['candidate']['status'] == 'runtime_error']
    if errors:
        last_line = errors[0].get('stderr', '').strip().splitlines()
        parts.append(f'{len(errors)} supplied-case executions raised runtime errors.' +
                     (' First error: ' + last_line[-1][:180] + '.' if last_line else ''))
    capped = [role.title() for role, output in record.get('roles', {}).items()
              if output.get('finish_reason') == 'length']
    if capped:
        parts.append(', '.join(capped) + ' reached the fixed output-token limit. No retry or repair was performed.')
    return ' '.join(parts)


def render(record, destination):
    root = Path(destination)
    fixture = record.get('kind') == 'integration_test'
    roles = record.get('roles', {})
    complete_roles = all(role in roles for role in ('planner', 'programmer', 'tester'))
    if fixture:
        title = 'Software test fixture - not model evidence'
    elif not roles:
        title = 'Pending model execution'
    elif record.get('kind') != 'real_model_demonstration':
        title = 'Unverified record - not model evidence'
    elif not complete_roles:
        title = 'Partial model record - execution interrupted'
    elif record['status'] != 'completed':
        title = 'Recorded model outputs - evaluation incomplete'
    else:
        title = 'Completed model demonstration'
    checkpoint = ('Not applicable: software fixture; no model loaded.' if fixture else
                  record.get('config', {}).get('checkpoint') or 'Pending: Jerry has not supplied the checkpoint.')
    setup = ('The software fixture follows the planned role sequence; no model is loaded.' if fixture else
             ('The run used one shared checkpoint with fresh role contexts and one sequential pass.' if complete_roles else
              'The planned run uses one shared checkpoint with fresh role contexts and one sequential pass.'))
    baseline = record.get('config', {}).get('model_source') == 'public_baseline'
    model_note = ''
    if baseline:
        config = record['config']
        identity = record.get('model_identity', {})
        model_note = (' Public baseline: Q4_K_M quantization, ' +
                      identity.get('execution_backend', config['loading'].get('backend', 'not recorded')) +
                      ' on Apple M2 (8 GB RAM). Context: 2,048 tokens; Planner/Programmer/Tester output limits: '
                      '512/768/512; greedy generation, seed 17. This is not the training team\'s trained checkpoint '
                      'or evidence of improved expert specialization.')
    text = (
        r'\section{Planner--Programmer--Tester demonstration}' + '\n' +
        r'\textbf{' + tex(title) + r'.} Status: ' + tex(record['status']) + '.\n\n' +
        r'\paragraph{Setup.} We use CodeContests+ sample 1103/A (Grid game) from Jerry\textquotesingle s '
        r'archive. ' + tex(setup) + ' The Planner proposes an algorithm, the Programmer writes Python, '
        'and the Tester identifies issues and proposes test cases. The original statement and public '
        'examples accompany each role. Reference plans, solutions, and reference Tester outputs are '
        'excluded from prompts. There is no automatic repair loop.\n\n' +
        r'\noindent\textbf{Checkpoint:} ' + tex(checkpoint) + tex(model_note) + '\n\n' + diagram(record, title) + '\n\n' +
        r'\paragraph{Verification.} The independent checker simulates the board, rejects overlaps '
        'and out-of-bounds placements, and clears full rows and columns simultaneously. Multiple outputs '
        'can be valid, so exact text matching is inappropriate. The isolated evaluator executes Python '
        'with network access disabled and bounded time, memory, and output. Supplied case inputs and '
        'Tester-generated inputs are evaluated separately. Tester predictions are checked against the '
        'grid rules; they never become expected answers for judging the program.\n\n' +
        r'\paragraph{Observed outcome.} ' + tex(outcome(record)) + '\n')
    if record.get('error'):
        text += '\n' + r'\paragraph{Recorded interruption.} ' + tex(record['error']) + '\n'
    (root / 'report-fragment.tex').write_text(text)
    (root / 'report.tex').write_text(
        r'\documentclass[10pt]{article}' + '\n' + r'\usepackage[margin=0.7in]{geometry}' + '\n' +
        r'\usepackage[T1]{fontenc}' + '\n' + r'\usepackage{textcomp,tikz}' + '\n' +
        r'\usetikzlibrary{positioning,arrows.meta,calc}' + '\n' +
        r'\begin{document}' + '\n' + text + '\n' + r'\end{document}' + '\n')
