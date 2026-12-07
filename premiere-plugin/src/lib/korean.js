// 한국어 조사 고르기 (이름이 바뀌어도 문장이 자연스럽도록)
"use strict";

const LATIN_VOWEL_ENDINGS = /[aeiouyw]$/i;

/** 단어 끝에 받침이 있는지 (한글이 아니면 영어 발음 기준으로 대략 판단) */
function hasFinalConsonant(word) {
  const text = String(word || "").trim();
  if (!text) return false;
  const last = text[text.length - 1];
  const code = last.charCodeAt(0);
  if (code >= 0xac00 && code <= 0xd7a3) return (code - 0xac00) % 28 !== 0;
  if (/[0-9]/.test(last)) return "013678".includes(last); // 영(0) 일 삼 육 칠 팔
  if (/[a-z]/i.test(last)) return !LATIN_VOWEL_ENDINGS.test(text);
  return false;
}

/** "이/가" */
function subject(word) {
  return `${word}${hasFinalConsonant(word) ? "이" : "가"}`;
}

/** "을/를" */
function object(word) {
  return `${word}${hasFinalConsonant(word) ? "을" : "를"}`;
}

module.exports = { hasFinalConsonant, subject, object };
