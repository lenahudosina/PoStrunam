const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('index.html', 'utf8');
function code(from, to) {
    const start = html.indexOf(from);
    const end = html.indexOf(to, start + from.length);
    assert(start >= 0 && end > start);
    return html.slice(start,end);
}
const context = {
    normalizeChord: name => /^[A-G][#b]?m?$/.test(name) ? name : null,
    makeChord: (name,duration,lyric) => ({name,duration,lyric}),
    restStep: (duration,start) => ({duration,start}),
};
vm.createContext(context);
vm.runInContext([
    code('function chordTokens(', 'function parseTabs('),
    code('function lyricAtTime(', 'function updatePlayingLyric('),
    'this.chart = parseChordChart; this.currentLine = lyricAtTime; this.clock = createLyricClock;',
].join('\n'),context);

const chart = context.chart(['C            Em','Свет в окне, ночь на дворе','[Am]Тихо [F]в доме']);
assert.deepEqual(Array.from(chart, row => [row.name,row.lyric]), [
    ['C','Свет в окне,'],['Em','ночь на дворе'],['Am','Тихо'],['F','в доме'],
]);
const clock = context.clock([
    {text:'Следующая строка',timestamp:[21,24]},
    {text:'Первая строка',timestamp:[13.49,20.49]},
]);
assert.equal(context.currentLine(clock,13.48),'');
assert.equal(context.currentLine(clock,13.49),'Первая строка');
assert.equal(context.currentLine(clock,15.39),'Первая строка');
assert.equal(context.currentLine(clock,20.49),'');
assert.equal(context.currentLine(clock,21),'Следующая строка');
console.log('score and lyric timing: OK');
