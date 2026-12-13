import pathlib
root=pathlib.Path(__file__).resolve().parent.parent
# Windows 預設 locale 編碼為 cp950，main.py/README 含 cp950
# 編不出的字元（・/… 等），必須顯式 utf-8 讀取。
main=(root/'sv_ai_v2/main.py').read_text(encoding='utf-8')
readme=(root/'sv_ai_v2/README.md').read_text(encoding='utf-8')
assert '找不到牌表檔案' in main and 'FileNotFoundError' in main
assert '13 套主流構築' in readme and 'compile_effects_llm.py --provider local' in readme
for mode in ['crawl','train','live','diag','import-deck','build-meta','bench','match-report']:
    assert mode in main and mode in readme, mode
upd=(root/'sv_ai_v2/update.bat').read_bytes().decode('utf-8')
assert 'compile_effects_llm.py' in upd and 'build-meta' in upd
st=(root/'sv_ai_v2/start_train.bat').read_bytes().decode('utf-8')
# Step37C: bat 改純 ASCII 英文提示，見 test_step37c.py
assert '13 meta decks' in st and 'evaluation' in st
print('step19 ok')
