# Resumen de Resultados

## Escenario sin rescate
- **Desastres:** Gigantotermia + Micro-colapso.
- **Heterocigosidad:** 0.866 → 0.849 (pérdida leve).
- **Alelos distintos:** 13 → 12.
- **Fitness promedio:** 0.561 → 0.555.
- **Mortalidad:** 31.7 %.
- **Notas:** La población mantuvo la diversidad casi intacta; la falta de criobanco no impidió sobrevivientes amplios.
- **Gráfico:** `grafico_sin_rescate_20251208_233419.png`.

## Escenario con rescate
- **Desastres:** Gigantotermia + Micro-colapso.
- **Heterocigosidad:** 0.859 → 0.000 (colapso total).
- **Alelos distintos:** 12 → 1.
- **Fitness promedio:** 0.548 → 0.747 (solo sobrevive una élite muy apta).
- **Mortalidad:** 98.3 %.
- **Notas:** El rescate inicial no bastó; los linajes reintroducidos seguían vulnerables al segundo desastre.
- **Gráfico:** `grafico_con_rescate_20251208_233610.png`.

## Comparativa dual
- **Heterocigosidad:** sin rescate 0.905 → 0.902 vs con rescate 0.910 → 0.000.
- **Alelos:** sin rescate 16 → 15 vs con rescate 14 → 1.
- **Mortalidad:** 32.2 % vs 99.4 %.
- **Conclusión:** En esta corrida, el rescate genético **no** mitigó la pérdida de diversidad; incluso aumentó la vulnerabilidad porque el banco reintrodujo linajes que el segundo desastre eliminó de inmediato.
- **Gráfico combinado:** `grafico_dual_20251208_233417.png`.

## Próximos pasos sugeridos
1. Ajustar el muestreo cryo (tomar un porcentaje mayor, o ponderar por robustez).
2. Reprogramar la reintroducción (antes del segundo desastre o en varias tandas).
3. Explorar desastres asimétricos para comprobar si el rescate ayuda frente a otros selectores.
4. Ejecutar múltiples replicaciones para promediar resultados y reducir ruido estocástico.
