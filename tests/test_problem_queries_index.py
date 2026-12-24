from __future__ import annotations

from tests.conftest import split_chunk


def contextual_chunks(demo_chunks: list[str], title: str) -> list[tuple[str, str]]:
    result = []
    for chunk in demo_chunks:
        header, body = split_chunk(chunk)
        if title in header:
            result.append((header, body))
    return result


def test_ac_6_1_patronage_contract_termination_article_175(demo_chunks):
    matches = contextual_chunks(demo_chunks, "Статья 175. Договор патронатного воспитания")
    assert matches, "В индексе нет статьи 175 КоБС"
    assert any(
        "Договор патронатного воспитания может быть расторгнут досрочно" in body
        for _, body in matches
    )
    assert all("Статья 175. Договор патронатного воспитания" in header for header, _ in matches)


def test_ac_6_2_transfer_to_another_locality_requires_consent_articles_321_and_33(demo_chunks):
    art_321 = contextual_chunks(demo_chunks, "Статья 321. Временный перевод")
    assert art_321, "В индексе нет статьи 321 ТК («Временный перевод»)"
    assert any("письменного согласия работника" in body for _, body in art_321)
    assert any(
        "Наниматель имеет право временно перевести работника на другую работу" in body
        for _, body in art_321
    )

    art_33 = contextual_chunks(
        demo_chunks, "Статья 33. Временный перевод в связи с производственной необходимостью"
    )
    assert art_33, "В индексе нет статьи 33 ТК"
    assert any(
        "Временный перевод в связи с производственной необходимостью в другую местность "
        "допускается только с согласия работника" in body
        for _, body in art_33
    )


def test_ac_6_3_child_respect_for_heritage_is_article_190(demo_chunks):
    matches = contextual_chunks(demo_chunks, "Статья 190. Обязанности ребенка вне семьи")
    assert matches, "В индексе нет статьи 190 КоБС"
    relevant = [
        (header, body)
        for header, body in matches
        if "Ребенок обязан уважать историко-культурное наследие" in body
    ]
    assert relevant, "Текст о бережном отношении к наследию не попал в статью 190"
    for header, _ in relevant:
        assert "Статья 190. Обязанности ребенка вне семьи" in header
        assert "Статья 191" not in header


def test_ac_6_4_counterfeit_money_article_221_parts_1_and_2(demo_chunks):
    title = "Статья 221. Изготовление, хранение либо сбыт поддельных денег или ценных бумаг"
    matches = contextual_chunks(demo_chunks, title)
    assert matches, "В индексе нет статьи 221 УК"
    bodies = " ".join(body for _, body in matches)
    assert "1. Изготовление или хранение с целью сбыта" in bodies
    assert "2. Те же действия, совершенные повторно, либо организованной группой" in bodies
    assert "наказываются лишением свободы на срок от пяти до пятнадцати лет со штрафом" in bodies
    for header, body in matches:
        assert "Статья 221." in header
        assert "Незаконный оборот платежных инструментов" not in body
        assert "Нарушение правил о сделках с драгоценными металлами" not in body
