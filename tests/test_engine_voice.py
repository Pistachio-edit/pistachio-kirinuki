"""목소리 크기로 자막 시간 맞추기 (engine/voice.py — 6단계 사용자 확인).

사용자 확인: "자막이 말보다 2~3프레임 늦게 시작하고, 말이 이어지는데 일찍 끝남". 단어 정렬은 목소리보다 보통
0.03초 늦게 시작하고 0.15초 일찍 끝난다 (사용자 대본용 영상 131문장). 받아 적을 때 0.01초마다 잰 목소리 크기로
자막 시작·끝을 실제 목소리에 맞춘다. 배경 소리가 큰 곳(게임 방송)에서는 배경을 목소리로 보지 않는다.
"""

import base64

from clipcaption.engine import voice as vc
from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.transcript import Segment, Transcript, VoiceLevels, Word


def levels(parts, total=20.0, background=-70, step=0.01):
    """[(시작, 끝, dB), …] 그 밖은 background dB → VoiceLevels (값마다 그 시각)"""
    values = []
    for k in range(int(round(total / step))):
        t = k * step
        db = next((d for a, b, d in parts if a <= t < b), background)
        values.append(int(db) + 100)
    return VoiceLevels(0.0, step, base64.b64encode(bytes(values)).decode("ascii"))


def test_cue_start_and_end_move_to_the_voice():
    """단어 정렬 1.05~2.30초, 목소리 1.00~2.50초 (문장 끝 "…니다"의 약해지는 소리까지) → 목소리에 맞춘다"""
    voice = levels([(1.00, 2.20, -20), (2.20, 2.50, -40)])
    assert vc.fit_to_voice([(1.05, 2.30)], voice) == [(1.0, 2.5)]


def test_no_voice_levels_changes_nothing():
    assert vc.fit_to_voice([(1.05, 2.30)], None) == [(1.05, 2.30)]


def test_moves_are_limited():
    """시작은 0.3초, 끝은 0.6초까지만 (목소리가 더 길어도)"""
    voice = levels([(4.5, 6.75, -20)])
    assert vc.fit_to_voice([(5.0, 6.0)], voice) == [(4.7, 6.6)]


def test_continuous_sound_is_left_alone():
    """말 앞뒤 1초가 모두 소리로 차 있으면 배경을 잴 수 없어 옮기지 않는다 (이어서 말하는 곳, 큰 배경 소리)"""
    voice = levels([(0.0, 20.0, -20)])
    assert vc.fit_to_voice([(5.0, 6.0)], voice) == [(5.0, 6.0)]


def test_cues_move_within_the_pause_between_them():
    """앞 자막은 다음 자막의 말 시작을, 다음 자막은 앞 자막의 말 끝을 넘지 않는다"""
    voice = levels([(0.9, 2.1, -20), (2.6, 3.4, -20)])
    assert vc.fit_to_voice([(1.0, 2.0), (2.7, 3.3)], voice) == [(0.9, 2.1), (2.6, 3.4)]
    voice = levels([(1.0, 3.3, -20)])  # 두 말 사이가 이어진 소리
    spans = vc.fit_to_voice([(1.0, 2.0), (2.2, 3.0)], voice)
    assert spans[0][1] <= spans[1][0] and spans[1][1] == 3.3


def test_short_dips_are_bridged_but_pauses_end_the_voice():
    """받침 앞의 0.05초 멈춤은 같은 말 ("얘넨가봐"), 0.15초 넘는 조용한 곳에서는 끝"""
    voice = levels([(1.0, 2.0, -20), (2.05, 2.30, -25), (2.45, 2.80, -25)])
    assert vc.fit_to_voice([(1.0, 1.98)], voice) == [(1.0, 2.3)]


def test_loud_background_is_not_taken_for_voice():
    """게임 방송: 배경 소리(-28dB)가 말(-22dB)과 거의 같으면 옮기지 않는다 (배경음악을 목소리로 보고 자막을 일찍 띄우지 않게)"""
    voice = levels([(5.0, 6.0, -22)], background=-28)
    assert vc.fit_to_voice([(5.2, 5.8)], voice) == [(5.2, 5.8)]


def test_voice_above_loud_background_is_found():
    """배경(-35dB)보다 확실히 큰 목소리(-10dB)는 배경 위에서도 찾는다 (게임 방송 "얘넨가봐" 끝: 209.63 → 210.1초쯤)"""
    voice = levels([(5.0, 6.5, -10)], background=-35)
    assert vc.fit_to_voice([(5.1, 6.0)], voice) == [(5.0, 6.5)]


def test_premiere_offset():
    """Premiere용(앞을 1.183초 잘라 낸 자막 시각) — 목소리 크기는 원본 파일 시각이라 그만큼 더해서 본다"""
    voice = levels([(3.00, 4.50, -20)])
    start, end = vc.fit_to_voice([(1.85, 3.0)], voice, offset=1.183)[0]
    assert abs(start - (3.0 - 1.183)) < 0.011 and abs(end - (4.5 - 1.183)) < 0.011


def test_unvoiced_word_in_a_quiet_recording():
    """조용한 녹음: 끊긴 말 뒤의 조용한 곳에 몰아 붙인 낱말은 목소리 없음, 말소리 끝자락에 걸친 낱말은 목소리"""
    voice = levels([(15.1, 16.75, -15)], background=-75)
    context = (15.1, 17.0)
    assert vc.unvoiced(vc.Levels(voice), 16.80, 17.00, context)  # "만독불침처럼" (0.2초에 6음절)
    assert not vc.unvoiced(vc.Levels(voice), 16.76, 16.78, context)  # "속" (말소리 끝자락)


def test_unvoiced_is_not_judged_over_loud_background():
    """게임 방송처럼 배경 소리가 큰 곳에서는 작은 목소리와 구별하지 못하므로 '목소리 없음'으로 보지 않는다"""
    voice = levels([(8.0, 8.06, -31)], background=-48)
    assert not vc.unvoiced(vc.Levels(voice), 8.07, 8.19, (7.88, 8.19))


def test_build_cues_fits_cues_to_voice():
    """자막 만들기: 단어 시간 대신 목소리 시작·끝 (프레임 맞춤 전에)"""
    words = [Word("오늘", 1.69, 1.93), Word("제가", 2.02, 2.22)]
    t = Transcript("ko", [Segment(1.69, 2.22, "오늘 제가", words)], aligned=True,
                   voice=levels([(1.66, 2.45, -20)]))
    cue = build_cues(t, CueOptions(min_duration=0))[0]
    assert (cue.start, cue.end) == (1.66, 2.45)
    t.voice = None
    cue = build_cues(t, CueOptions(min_duration=0))[0]
    assert (cue.start, cue.end) == (1.69, 2.22)


def test_voice_levels_survive_saving():
    voice = levels([(1.0, 2.0, -20)], total=3.0)
    t = Transcript("ko", [], voice=voice)
    again = Transcript.from_dict(t.to_dict())
    assert again.voice == voice
    assert Transcript.from_dict({"segments": []}).voice is None  # 예전 결과


def test_cue_start_does_not_depend_on_how_the_cues_are_split():
    """같은 말을 자막 하나로 쓰든 둘로 나누든 시작이 같다 — 말의 큰 소리를 자막 길이와 상관없이 2초 동안의 말로 잰다
    (6단계 사용자 확인: '대본 그대로'에서 "사람이 정말"만 따로 자막이 되자 2프레임 늦게 뜸 — "ㅅ"처럼 약하게 시작하는 소리)"""
    voice = levels([(0.95, 1.05, -45), (1.05, 1.15, -10), (1.15, 1.5, -25), (1.6, 3.0, -25)])
    whole = vc.fit_to_voice([(1.05, 3.0)], voice)
    split = vc.fit_to_voice([(1.05, 1.5), (1.6, 3.0)], voice)
    assert whole[0][0] == split[0][0] == 0.95
