// Raster addresses are row-major. The linear browser tensor stores all biases last.
export function point({width,height,cols,rows},index){
  return [Math.floor((index%cols+0.5)*width/cols),
          Math.floor((Math.floor(index/cols)+0.5)*height/rows)];
}

export function nativeRule({format,width,height,cols,rows,strict}){
  const layout=cols===67?'Сначала ядра и их смещения, затем выходные веса и смещения.':'На каждый класс отведено 5 строк. Первым идёт смещение, за ним 784 веса.';
  const status=strict?'Размер и формат совпали.':'Формат не пройден. Отдельная проверка по центрам ячеек.';
  return 'Запрошен PNG '+cols+' × '+rows+', получен '+format+' '+width+' × '+height+'. '+status+
    ' Один исходный пиксель даёт одно число (R − B) / 255. '+layout;
}
