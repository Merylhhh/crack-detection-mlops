def test_invalid_and_reset(page):
    page.goto("http://127.0.0.1:8000/ui")
    page.set_input_files("#file", {"name":"test.pdf","mimeType":"application/pdf","buffer":b"%PDF"})
    page.click("#run")
    page.get_by_text("Choisis un fichier JPEG ou PNG.").wait_for()
    page.click("#reset")
    assert page.locator("#msg").inner_text() == "En attente d’une image"
