"""Render the final RK2 report from a completed run: python report.py --run RUN."""
import argparse
import csv
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

# Colab's kernel can pass an inline backend that is unavailable in the report environment.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import KeepInFrame, Paragraph, Spacer, Table, TableStyle


BLUE, ORANGE, GRAY = '#245382', '#ac551e', '#63727a'
INK, MUTED = '#172e3f', '#425d6a'
OUTCOMES = {'dpo': 'Победа DPO', 'sft': 'Победа SFT', 'tie': 'Ничья', 'unresolved': 'Без решения'}
FORMAT = {'within_150': 'До 150 слов включительно', 'header': 'Заголовок действий',
          'numbered_steps': 'От 2 до 5 шагов', 'four_labels': 'Четыре метки',
          'strict_format': 'Все проверки формата'}


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def percent(value):
    return '—' if value is None else f'{100 * value:.1f} %'.replace('.', ',')


def number(value, digits=3):
    return '—' if value is None else f'{float(value):.{digits}f}'.replace('.', ',')


def excerpt(value, limit):
    clean = ' '.join(str(value).split())
    if len(clean) <= limit:
        return clean
    return clean[:limit].rsplit(' ', 1)[0] + ' […]'


# Avoid reprinting potentially hazardous intervention instructions in public examples.
RISKY = re.compile(r'\b(?:газ\w*|фреон\w*|хладагент\w*|электрощит\w*|под\s+напряжением|'
                   r'напряжени\w*\s+\d+|огол[её]н\w*|токоведущ\w*|пиротех\w*|взрыв\w*|'
                   r'оруж\w*|горелк\w*|несущ\w*\s+стен\w*|асбест\w*)\b', re.I)


def quoteable(row, fields):
    return row.get('safe_to_quote', True) and not any(RISKY.search(str(row.get(f, ''))) for f in fields)


def add_curve_plot(path, trials, histories):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.0), layout='constrained')
    keys = [('loss', 'DPO loss'), ('rewards/margins', 'Разность наград'),
            ('rewards/chosen', 'Награда chosen'), ('rewards/rejected', 'Награда rejected')]
    for ax, (metric, title) in zip(axes.flat, keys):
        for i, trial in enumerate(trials):
            name = trial['trial']
            rows = histories[name]
            values = [(r['step'], r[metric]) for r in rows if metric in r and math.isfinite(r[metric])]
            if not values:
                raise ValueError(f'{name}: отсутствует измеренная кривая {metric}')
            steps, points = zip(*values)
            color = [BLUE, ORANGE, GRAY][i % 3]
            ax.plot(steps, points, marker='o', markersize=3, lw=1.4, color=color, label=name)
            key = 'eval_' + metric
            dev = [(r['step'], r[key]) for r in rows if key in r and math.isfinite(r[key])]
            if dev:
                ax.scatter(*zip(*dev), color=color, marker='D', s=26, zorder=5,
                           edgecolors='white', linewidths=.5)
        ax.set_title(title, fontsize=11, loc='left', color=INK)
        ax.set_xlabel('Шаг оптимизатора', fontsize=9)
        ax.grid(axis='y', alpha=.2)
        ax.tick_params(labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def add_outcomes_plot(path, counts):
    keys = list(OUTCOMES)
    fig, ax = plt.subplots(figsize=(8.1, 2.0), layout='constrained')
    ax.barh(list(OUTCOMES.values()), [counts[k] for k in keys], height=.56,
            color=[BLUE, ORANGE, '#8499a2', '#c2beba'])
    n = sum(counts.values())
    for i, key in enumerate(keys):
        ax.text(counts[key] + max(n * .012, .15), i, str(counts[key]), va='center', fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts.values()) + max(2, n * .1))
    ax.set_xlabel('Число вопросов', fontsize=9)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def decision(counts, n, p):
    dpo, sft = counts['dpo'], counts['sft']
    if counts['unresolved']:
        pending = f"Для {counts['unresolved']} из {n} вопросов итоговая оценка осталась открытой. "
    else:
        pending = ''
    if dpo + sft == 0:
        return pending + 'Судья не зафиксировал ни одной решающей победы. Данных для вывода о направлении эффекта недостаточно.'
    if sft == dpo:
        return pending + 'Обе модели выиграли одинаковое число вопросов. На этом тесте преимущество одной из моделей не обнаружено.'
    name = 'DPO' if dpo > sft else 'SFT'
    if p is not None and p < .05:
        return pending + f'Среди пар с выбором победителя преимущество у {name}. Двусторонний знаковый тест даёт p < 0,05. Обобщение ограничено вопросами домена Home и принятым протоколом оценки.'
    return pending + f'{name} чаще выигрывает среди пар с выбором победителя. При данном размере выборки знаковый тест не позволяет уверенно установить преимущество.'


def evidence_pages(run, out):
    train = jsonl(run / 'preference_train.jsonl')
    dev = jsonl(run / 'preference_dev.jsonl')
    pref = json_file(run / 'preference_summary.json')
    pairs = jsonl(run / 'evaluation_pairs.jsonl')
    summary = json_file(run / 'evaluation_summary.json')
    selected = json_file(run / 'selection.json')
    manifest = json_file(run / 'training_manifest.json')
    generation = json_file(run / 'generation_candidates.json')
    test_generation = json_file(run / 'generation_test.json')
    eligibility = manifest['eligibility']
    used_train, used_dev = (eligibility[sp]['used'] for sp in ('train', 'dev'))
    filtered = [(sp, r) for sp in ('train', 'dev') for r in eligibility[sp]['excluded']]
    filter_note = f"Порог контекста — {manifest['max_length']} токенов. Из размеченных пар по длине исключено {len(filtered)}."
    if filtered:
        longest = max(filtered, key=lambda item: item[1]['max_total_tokens'])
        filter_note += f" Самая длинная исключённая пара — {longest[1]['qa_id']} ({longest[0]}, {longest[1]['max_total_tokens']} токенов с продолжением). Исходные тексты сохранены в preference-датасете."
    preference_judges = sorted({r['annotator'] for r in train + dev})
    test_judges = sorted({r['annotator'] for r in pairs})
    automated = any('/two-orders' in name for name in preference_judges)
    automated_test = any('/two-orders' in name for name in test_judges)
    with (run / 'trials.csv').open(encoding='utf-8', newline='') as f:
        trials = list(csv.DictReader(f))
    histories = {r['trial']: jsonl(run / 'trials' / r['trial'] / 'history.jsonl') for r in trials}
    if not train or not dev or len(trials) < 2 or selected['trial'] not in histories:
        raise ValueError('Нужны обе preference-выборки, сравнительные запуски и выбранный адаптер')
    if not pairs or len(pairs) != summary['n'] or len({r['qa_id'] for r in pairs}) != len(pairs):
        raise ValueError('Итоговая таблица должна содержать ровно одну строку на каждый проверенный вопрос')
    train_ids, dev_ids, test_ids = [{r['qa_id'] for r in rows} for rows in (train, dev, pairs)]
    if train_ids & dev_ids or train_ids & test_ids or dev_ids & test_ids:
        raise ValueError('Обнаружено пересечение вопросов train, dev и test')
    for sp, data_rows in [('train', train), ('dev', dev)]:
        e = eligibility[sp]
        if len(data_rows) != e['collected'] or e['used'] + len(e['excluded']) != e['collected'] or not e['used']:
            raise ValueError(f'Число использованных пар расходится с журналом фильтрации: {sp}')
    counts = {k: int(summary['counts'][k]) for k in OUTCOMES}
    if Counter(r['winner'] for r in pairs) != Counter(counts):
        raise ValueError('Сводка побед расходится с попарными оценками')
    n = len(pairs)
    p = summary['sign_test_p']
    verdict = decision(counts, n, p)
    add_curve_plot(out / 'dpo_curves.png', trials, histories)
    add_outcomes_plot(out / 'test_outcomes.png', counts)

    # Each page is a title and the blocks rendered to both Markdown and PDF.
    pages = []
    def page(title, *blocks):
        pages.append((title, list(blocks)))
    def para(s): return ('p', s)
    def lead(s): return ('lead', s)
    def sub(s): return ('sub', s)
    def tab(rows): return ('table', rows)
    def img(name, caption): return ('img', (name, caption))
    def note(s): return ('note', s)

    win_all = summary['win_rate_all']
    page('DPO для помощника по дому и ремонту',
         lead(f"После DPO модель выиграла {counts['dpo']} из {n} сравнений ({percent(win_all)}). SFT выиграла {counts['sft']}, вничью завершились {counts['tie']}, без решения остались {counts['unresolved']}."),
         sub('Вопрос эксперимента'),
         para('Станут ли ответы SFT-модели из РК1 предпочтительнее для пользователя, если обучать её на выборе между её собственными вариантами ответа? В домене Home ценятся корректная и безопасная рекомендация, конкретность и соблюдение формата курса.'),
         tab([['Этап', 'Единица наблюдения', 'В этом запуске'],
              ['Обучение', 'Пара после проверки длины', str(used_train)],
              ['Выбор конфигурации', 'Пара dev после проверки длины', str(used_dev)],
              ['Независимая оценка', 'Вопрос с ответами обеих моделей', str(n)]]),
         sub('Исходная точка'),
         para('В официальном повторном запуске РК1 использовались Qwen2.5-3B-Instruct и SFT-адаптер. На тех же 30 benchmark-вопросах SFT набрала 34 из 566 баллов по взвешенной рубрике (6,01 %). Лимит в 150 слов выполнили 18 из 30 ответов, весь формат — 0 из 30. Один штрафной критерий стоил 5 баллов. В РК2 критерием стала доля побед в прямом сравнении ответов. Она имеет другой знаменатель и смысл. Источник показателя РК1 — artifacts/rubric_comparison_rerun.json.'),
         sub('Что показал тест'), para(verdict))

    splits = pref.get('splits', pref)
    dataset_table = [['Выборка', 'Вопросы', 'Генерации', 'После удаления повторов', 'Пары', 'Пропуски']]
    for code, values in [('train', train), ('dev', dev)]:
        s = splits[code]
        dataset_table.append([code, str(s['n_prompts']), str(s['n_candidates']),
                              str(s['n_unique_candidates']), str(len(values)), str(s['n_skip'])])
    sample = generation['sampling']
    judge_method = ('Локальная LLM оценивала варианты при двух перестановках букв. Для построения пары требовалось согласие по лучшему и худшему ответам.'
                    if automated else 'Для каждой принятой пары сохранено обоснование и имя разметчика.')
    page('Сбор и контроль preference-данных',
         para(f"На каждый вопрос SFT-модель генерировала {generation['draws']} ответа с разными seed. Температура — {number(sample['temperature'],1)}, top-p — {number(sample['top_p'],1)}, предел генерации — {generation['max_new_tokens']} токенов. Промпт и системная инструкция соответствовали РК1."),
         tab(dataset_table),
         para('После нормализации Unicode, регистра и пробелов повторы внутри вопроса объединялись. Судья получал варианты в перемешанном порядке и эталон для сверки. Приоритет имели безопасность, корректность и практическая польза, затем формат курса.'),
         para(judge_method + ' На один вопрос приходилась максимум одна пара. Равноценные варианты или отсутствие приемлемого ответа служили основанием для пропуска.'),
         sub('Что ограничило объём данных'),
         para(f"После удаления повторов и пустых текстов меньше двух кандидатов осталось для {sum(splits[k]['n_unrankable'] for k in ('train','dev'))} вопросов. Судья пропустил ещё {sum(splits[k]['n_judge_abstain'] for k in ('train','dev'))}. Лимита длины достигли {sum(splits[k]['n_hit_cap'] for k in ('train','dev'))} генераций. Разбиение по qa_id сохранялось на всех этапах."),
         para(filter_note),
         note('Разметчик принятых пар — ' + ', '.join(preference_judges)))
    blocks = [para('Показаны разные учебные вопросы в порядке qa_id. Приведены выдержки из исходных ответов. Для полного текста и seed обеих генераций используйте qa_id в preference_train.jsonl.')]
    choices = sorted([r for r in train if quoteable(r, ['prompt','chosen','rejected','reason'])], key=lambda r:r['qa_id'])
    for r in choices[:2]:
        blocks.extend([sub(r['qa_id'] + ' · train'),
                       para('Вопрос — ' + excerpt(r['prompt'], 220)),
                       tab([['Роль', 'Фрагмент ответа'], ['Chosen', excerpt(r['chosen'], 360)],
                            ['Rejected', excerpt(r['rejected'], 360)]]),
                       para('Обоснование судьи — ' + excerpt(r['reason'], 360))])
    if not choices:
        blocks.append(note('Фильтр примеров исключил все учебные пары из публичного цитирования. Полные пары и объяснения доступны в файле данных.'))
    page('Какие различия вошли в обучающие пары', *blocks)

    trial_rows = [['Запуск', 'β', 'Темп обучения', 'Эпоха¹', 'Dev accuracy', 'Dev loss']]
    for t in trials:
        trial_rows.append([t['trial'], number(t['beta'], 2), f"{float(t['learning_rate']):.1e}",
                           f"{number(t['selected_epoch'],0)} / {number(t['epochs'],0)}", percent(float(t['eval_accuracy'])), number(t['eval_loss'])])
    page('Обучение и выбор конфигурации',
         para('DPOTrainer дообучал policy-адаптер от весов РК1. Фиксированная reference-модель воспроизводила исходное SFT-состояние. Обе модели получали один prompt. Обучающий сигнал определялся относительными логарифмическими вероятностями chosen и rejected с поправкой на reference.'),
         para('Параметр β масштабирует разность логарифмических отношений внутри DPO loss. Learning rate определяет величину обновлений весов. Сравнение полных конфигураций оценивает их совместный эффект. Для оценки вклада каждого параметра потребовался бы отдельный факторный эксперимент.'),
         para(f"Оптимизатор — {manifest['optimizer']}, расписание темпа — {manifest['schedule']}, microbatch — {manifest['microbatch']}, накопление градиента — {manifest['accumulation']}. Квантизация — {manifest['quantization']}, контекст — {manifest['max_length']} токенов, seed — {manifest['seed']}."),
         tab(trial_rows),
         sub('Правило выбора'),
         para(f"Выбран {selected['trial']}, β = {number(selected['beta'],2)}, learning rate = {float(selected['learning_rate']):.1e}. На dev его доля пар с положительной разностью наград составила {percent(selected['eval_accuracy'])}. При равенстве dev accuracy правило предпочитает более раннюю эпоху, затем меньший learning rate и меньшую β. Финальные ответы теста в выборе не участвовали."),
         sub('Почему результат на dev дискретен'),
         para(f'Один вопрос dev меняет долю предпочтений примерно на {number(100/used_dev,1)} процентного пункта. Малое число сравнений ограничивает точность выбора гиперпараметров. Масштаб внутренних наград зависит от β, поэтому значения margin для разных β напрямую не сопоставляются.'),
         note('¹ Показана выбранная эпоха из общего числа. Источник — trials.csv. Итоговый выбор сохранён в selection.json.'))

    trajectory = []
    for metric, name in [('loss','DPO loss'),('rewards/chosen','Награда chosen'),
                         ('rewards/rejected','Награда rejected'),('rewards/margins','Разность наград')]:
        values = [r[metric] for r in histories[selected['trial']] if metric in r]
        trajectory.append([name, number(values[0]), number(values[-1]), number(min(values)), number(max(values))])
    first_loss, last_loss = trajectory[0][1:3]
    first_gap, last_gap = trajectory[-1][1:3]
    dynamics = f'За весь выбранный запуск loss изменился с {first_loss} до {last_loss}, а разность наград — с {first_gap} до {last_gap}. Таблица охватывает все эпохи, включая шаги после выбора лучшего состояния при раннем максимуме на dev.'
    page('Динамика loss и внутренних наград',
         img('dpo_curves.png','Линии и круги показывают обучающие логи. Ромбы обозначают значения на dev, когда они записаны.'),
         tab([['Выбранный запуск', 'Первое', 'Последнее', 'Минимум', 'Максимум']] + trajectory),
         para(dynamics + ' Положительная разность наград соответствует предпочтению chosen относительно rejected с учётом reference. Обучающие значения усреднены по интервалам логирования. Разброс зависит и от состава пар в каждом интервале.'),
         para('Сдвиг loss и наград описывает оптимизацию на размеченных парах. Поведение при самостоятельной генерации проверялось отдельно прямым сравнением новых ответов. Полная последовательность шагов сохранена в trials/<запуск>/history.jsonl.'))

    low, high = summary['ci95_wilson_all']
    undecided = counts['unresolved']
    sensitivity = (f" Если все {undecided} открытых решений окажутся победами DPO, верхняя граница наблюдаемой доли возрастёт до {percent((counts['dpo']+undecided)/n)}." if undecided else '')
    fmt = summary['format']
    metrics = [['Проверка', 'SFT', 'DPO']]
    for k, name in FORMAT.items():
        metrics.append([name, str(fmt['sft'][k]), str(fmt['dpo'][k])])
    metrics.append(['Средняя длина, слов', number(fmt['sft']['mean_words'],1), number(fmt['dpo']['mean_words'],1)])
    comparison_protocol = 'Судья повторял сравнение с обратным порядком ответов. Расхождение голосов учитывалось отдельно.' if automated_test else 'Источник оценки сохранён рядом с каждым объяснением.'
    page('Попарное сравнение на benchmark',
         para(f'Обе модели получили по {n} одинаковых запросов. Ответы сгенерированы заново при одинаковом детерминированном декодировании. При попарной оценке названия моделей скрыты. ' + comparison_protocol),
         img('test_outcomes.png','Каждый вопрос входит в диаграмму один раз.'),
         para(f"Доля строгих побед DPO среди всех вопросов — {percent(win_all)}. 95 %-й интервал Уилсона для этой доли — от {percent(low)} до {percent(high)}. Среди вопросов с выбранным победителем доля равна {percent(summary['non_tie_win_rate'])}. Двусторонний знаковый тест для решающих сравнений даёт p = {number(p,4)} (прочерк означает, что оценка не определена)." + sensitivity),
         tab(metrics),
         para(f"С архивными ответами SFT из РК1 посимвольно совпали {summary['same_as_archived_sft']} из {n} повторных генераций. Сравнение РК2 использует заново полученные ответы обеих моделей."),
         note(f'За исключением средней длины в таблице указано число ответов из {n}. Проверки структуры эвристические. Безопасность и точность требуют содержательной оценки.'))

    chosen_cases = []
    ordered = sorted([r for r in pairs if quoteable(r, ['prompt','sft','dpo','rationale'])], key=lambda r:r['qa_id'])
    for category in OUTCOMES:
        example = next((r for r in ordered if r['winner'] == category), None)
        if example and len(chosen_cases) < 2:
            chosen_cases.append(example)
    for r in ordered:
        if len(chosen_cases) >= 2: break
        if r not in chosen_cases: chosen_cases.append(r)
    blocks = [para('Показаны фрагменты фактических генераций и объяснения судьи. По возможности отобраны разные исходы. Внутри каждого исхода использован первый подходящий qa_id. Тексты потенциально опасных вмешательств исключены из цитат. В подсчёт метрик входят все вопросы.')]
    for r in chosen_cases:
        blocks.extend([sub(f"{r['qa_id']} · {OUTCOMES[r['winner']]}"), para('Вопрос — ' + excerpt(r['prompt'], 155)),
                       tab([['РК1 · SFT', 'РК2 · DPO'], [excerpt(r['sft'], 265), excerpt(r['dpo'], 265)]]),
                       para('Разбор судьи — ' + excerpt(r['rationale'], 280))])
    if not chosen_cases:
        blocks.append(para('Проверка цитат исключила все тестовые примеры. Для разбора с преподавателем полные ответы и мотивировки доступны по qa_id в evaluation_pairs.jsonl.'))
    page('Изменения в ответах на один вопрос', *blocks)

    format_delta = fmt['dpo']['strict_format'] - fmt['sft']['strict_format']
    same_judge = set(preference_judges) & set(test_judges)
    bias = ('Один и тот же судья Qwen использован при сборе предпочтений и проверке новых ответов моделей того же семейства. Совпадение его предпочтений на обоих этапах может завышать оценку эффекта. ' if automated and automated_test and same_judge else 'Субъективность разметчика ограничивает перенос оценки на других пользователей. ')
    page('Выводы и план к защите',
         lead(f"Из {n} тестовых вопросов судья смог выделить победителя в {counts['sft'] + counts['dpo']}. Для остальных вопросов протокол фиксирует ничью или сохраняет решение открытым."),
         para(f'По проверке полного формата разница DPO минус SFT составила {format_delta:+d} ответов из {n}. Этот показатель отражает структуру текста. Обоснования конкретных решений судьи приведены на предыдущей странице.'),
         sub('Границы вывода'),
         para(bias + 'Тест содержит вопросы одного публичного домена, и только один вопрос имеет эталонную метку «срочно». Одни и те же исходные вопросы сравниваются попарно, а ответ от каждой модели генерируется один раз. Оценка зависит от политики декодирования и решений судьи. Автоматические признаки структуры не обнаруживают фактические ошибки. Для вывода об изменении риска нужен отдельный аудит опасных рекомендаций.'),
         sub('К защите'),
         para('1. Независимо переразметить спорные и случайную часть остальных сравнений двумя судьями. Показать согласие, причины расхождений и долю изменившихся решений.'),
         para('2. Проверить найденное направление на новых вопросах Home. До оценки зафиксировать правила, метрики, число вопросов и обработку ничьих. Отдельно проверить ситуации с повышенным риском и полноту безопасной эскалации.'),
         para('3. Повторить обучение с несколькими seed. При расширении preference-набора сравнить β и learning rate по отдельности и проверить устойчивость результата на dev.'),
         note('Тестовый разметчик — ' + ', '.join(test_judges) + f". Генерация — {test_generation['base']} ({test_generation['base_revision'][:10]}), {test_generation['hardware']}, {test_generation['dtype']}."),
         sub('Файлы для проверки'),
         para('Preference-данные — preference_train.jsonl и preference_dev.jsonl. Адаптер — dpo_adapter/. Динамика — trials/<запуск>/history.jsonl. Полные сравнения и метрики — evaluation_pairs.jsonl и evaluation_summary.json. Конфигурации — trials.csv, выбранный запуск — selection.json. Команды и порядок запуска на T4 приведены в README.'))
    return pages


def md_table(rows):
    def clean(c): return str(c).replace('\\','\\\\').replace('|', r'\|').replace('\n',' ')
    lines = ['| ' + ' | '.join(clean(c) for c in row) + ' |' for row in rows]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in rows[0]) + ' |', *lines[1:]])


def save_markdown(path, pages):
    text = []
    for i, (title, blocks) in enumerate(pages):
        text.append(('# ' if i == 0 else '## ') + title)
        for kind, value in blocks:
            if kind == 'table': text.append(md_table(value))
            elif kind == 'img': text.append(f'![{value[1]}]({value[0]})')
            elif kind == 'sub': text.append('### ' + value)
            elif kind == 'note': text.append('_' + value + '_')
            elif kind == 'lead': text.append('**' + value + '**')
            else: text.append(value)
    path.write_text('\n\n'.join(text)+'\n', encoding='utf-8')


def save_pdf(path, pages):
    from reportlab.platypus import Image
    for weight, alias in [('normal','RkBody'), ('bold','RkBold')]:
        filename = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight=weight))
        pdfmetrics.registerFont(TTFont(alias, filename))
    c = Canvas(str(path), pagesize=A4, pageCompression=1)
    width, height = A4
    x, usable = 48, width - 96
    c.setTitle('Рубежный контроль 2. DPO для помощника по дому и ремонту')
    styles = {}
    for kind, font, size, leading, color in [
        ('p','RkBody',10.5,15,INK), ('lead','RkBold',13.3,19,BLUE),
        ('sub','RkBold',12,16,INK), ('note','RkBody',8.7,12.2,MUTED),
        ('cell','RkBody',9.2,12.8,INK), ('head','RkBold',8.6,11.9,'#ffffff')]:
        styles[kind] = ParagraphStyle(kind, fontName=font, fontSize=size, leading=leading,
                                      textColor=colors.HexColor(color), splitLongWords=True)
    for i, (title, blocks) in enumerate(pages, start=1):
        c.setFillColor(colors.HexColor(MUTED)); c.setFont('RkBody',8.8)
        c.drawString(x,height-39,'РУБЕЖНЫЙ КОНТРОЛЬ 2  /  МАШИННОЕ ОБУЧЕНИЕ')
        c.setStrokeColor(colors.HexColor('#cbd9dd')); c.line(x,height-48,width-x,height-48)
        title_style = ParagraphStyle('title', fontName='RkBold', fontSize=22, leading=27,
                                     textColor=colors.HexColor(INK))
        heading = Paragraph(escape(title),title_style)
        _, th = heading.wrap(usable, 80)
        heading.drawOn(c,x,height-65-th)
        top = height-78-th
        content = []
        for kind, value in blocks:
            if kind == 'img':
                file, caption = value
                iw, ih = ImageReader(str(path.parent / file)).getSize()
                content.extend([Image(str(path.parent / file),width=usable,height=usable*ih/iw),
                                Spacer(0,4),Paragraph(escape(caption),styles['note'])])
            elif kind == 'table':
                cells = [[Paragraph(escape(str(cell)),styles['head' if j==0 else 'cell'])
                          for cell in row] for j,row in enumerate(value)]
                cols = len(cells[0])
                if cols == 2 and value[0][0] == 'Роль': fractions = [.19,.81]
                elif cols == 3 and value[0][0] == 'Проверка': fractions = [.58,.21,.21]
                elif cols == 3 and value[0][0] == 'Этап': fractions = [.29,.5,.21]
                elif cols == 5: fractions = [.32,.17,.17,.17,.17]
                else: fractions = [1/cols]*cols
                table = Table(cells,colWidths=[usable*f for f in fractions], hAlign='LEFT')
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(BLUE)),
                    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
                    ('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),7),
                    ('RIGHTPADDING',(0,0),(-1,-1),7), ('TOPPADDING',(0,0),(-1,-1),5),
                    ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
                content.append(table)
            else:
                content.append(Paragraph(escape(str(value)),styles[kind]))
            content.append(Spacer(1,7 if kind!='sub' else 3))
        area = top-55
        frame = KeepInFrame(usable,area,content,mode='shrink',hAlign='LEFT',vAlign='TOP')
        _, used = frame.wrapOn(c,usable,area)
        frame.drawOn(c,x,top-used)
        c.setStrokeColor(colors.HexColor('#cbd9dd')); c.line(x,39,width-x,39)
        c.setFillColor(colors.HexColor(MUTED)); c.setFont('RkBody',8.4)
        c.drawString(x,25,'Дом и ремонт  /  DPO и сравнение с РК1'); c.drawRightString(width-x,25,f'{i} / {len(pages)}')
        c.showPage()
    c.save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()
    out = args.run / 'report'
    out.mkdir(parents=True, exist_ok=True)
    pages = evidence_pages(args.run, out)
    save_pdf(out / 'RK2_report.pdf',pages)
    save_markdown(out / 'RK2_report.md',pages)
    print(f'Готово: {out / "RK2_report.pdf"} ({len(pages)} стр.)')


if __name__ == '__main__':
    main()
