# Configs do Strata (lane qwen4-35b-a3b)

O json vivo fica em ~/git/strata/terminal/strata-qwen4-35b-a3b-gsq-rco-q3kxxs.json (o fragment aponta pra la;
o nome do arquivo e historico: a lane comecou no Q3_K_XXS da era poly). Aqui fica a copia versionada de cada
estado que rodou em producao, pra rollback sem depender do checkout do Strata.

- strata-qwen4-35b-a3b-gsq-rco-iq3xxs.json — estado de producao 17/dez (aprovado pelo dono): IQ3_XXS, pack
  strata-pack-iq3xxs, ctx 204800, kv int8 + kv-resident 8192, reserva 1920, visao CPU (strata-vision), spec 2.
Rollback = copiar de volta pro caminho vivo e reiniciar a lane.
