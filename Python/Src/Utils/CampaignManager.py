"""Rotação automática de variantes na campanha de testes.

As variantes se revezam em blocos de ``tamanho_bloco`` lutas até cada uma completar
``lutas_por_variante``. O revezamento espalha efeitos de horário/sessão entre todas, em vez
de uma variante ficar com todo o começo e outra com todo o fim. A reentrada automática da
arena continua valendo entre as trocas.
"""


class CampaignManager:

    def __init__(self, nomes, lutas_por_variante, tamanho_bloco, ja_feitas=None):
        """ja_feitas: {nome: {'WIN': n, 'LOSS': n}} para retomar uma campanha interrompida."""
        self.queue = list(nomes)
        self.lutas_por_variante = lutas_por_variante
        self.tamanho_bloco = tamanho_bloco
        ja_feitas = ja_feitas or {}
        self.placar = {n: dict(ja_feitas.get(n, {'WIN': 0, 'LOSS': 0})) for n in self.queue}
        self.idx = 0
        self.lutas_no_bloco = 0
        if self.lutas(self.atual) >= self.lutas_por_variante:
            self.idx = -1  # começa na primeira variante com lutas pendentes
            self.advance()

    @property
    def atual(self):
        return self.queue[self.idx]

    def lutas(self, nome):
        return sum(self.placar[nome].values())

    def concluida(self):
        return all(self.lutas(n) >= self.lutas_por_variante for n in self.queue)

    def record_result(self, result):
        """Conta uma luta finalizada ('WIN' ou 'LOSS') para a variante corrente."""
        resultado = result if result in ('WIN', 'LOSS') else 'LOSS'
        self.placar[self.atual][resultado] += 1
        self.lutas_no_bloco += 1

    def should_switch(self):
        return (self.lutas_no_bloco >= self.tamanho_bloco
                or self.lutas(self.atual) >= self.lutas_por_variante)

    def advance(self):
        """Passa para a próxima variante com lutas pendentes.

        Retorna False se a campanha terminou. Pode continuar na mesma, se só ela falta.
        """
        n = len(self.queue)
        for passo in range(1, n + 1):
            i = (self.idx + passo) % n
            if self.lutas(self.queue[i]) < self.lutas_por_variante:
                self.idx = i
                self.lutas_no_bloco = 0
                return True
        return False

    def summary(self):
        lines = ["===== RESULTADO DA CAMPANHA ====="]
        for nome in self.queue:
            p = self.placar[nome]
            lines.append(f"  {nome}: {self.lutas(nome)} lutas | {p['WIN']} vitórias | "
                         f"{p['LOSS']} derrotas")
        lines.append("CSVs puros em dataset/test_runs/<variante>/ | agregados em all_model_tests.csv")
        lines.append("Compare com: python compare_results.py")
        return "\n".join(lines)
