const stages = {
 accepted:'Запрос принят', search:'Ищу в материалах конференции…', check:'Проверяю историю диалога…',
 model:'Жду ответа модели…', save:'Сохраняю результат…', waiting:'Сервер обрабатывает запрос…',
 retry:'Сбой связи с моделью. Повторю запрос…', limited:'Достигнут лимит запросов. Повторю попытку…',
 echo:'Возвращаю сообщение…'
}

export function explain(error) {
 if(error.name==='TimeoutError') return 'Сервер не ответил вовремя. Проверьте соединение и свои записи.'
 if(error.name==='AbortError') return 'Ожидание остановлено. Если вы меняли запись, проверьте её состояние.'
 if(error instanceof TypeError || !navigator.onLine) return 'Нет связи с приложением. Проверьте подключение и повторите запрос.'
 return error.message
}

export function headers(){
 return {Authorization:'Bearer demo-'+document.getElementById('person').value,'Content-Type':'application/json'}
}

function check(response){
 if(response.ok)return
 if(response.status===429)throw Error('Слишком много запросов. Попробуйте позже.')
 if(response.status===401)throw Error('Не удалось определить участника. Обновите страницу.')
 if(response.status===422)throw Error('Проверьте длину и формат сообщения.')
 throw Error('Сервер вернул ошибку '+response.status+'. Повторите запрос позже.')
}

export async function get(path){
 const response=await fetch(path,{headers:headers(),signal:AbortSignal.timeout(10000),cache:'no-store'})
 check(response)
 return response.json()
}

export async function submit(body,stream,controller,onProgress,onText){
 const signal=controller.signal
 const offline=()=>controller.abort(new TypeError())
 const timeout=()=>controller.abort(new DOMException('Тайм-аут','TimeoutError'))
 const deadline=setTimeout(timeout,95000)
 let watchdog
 const heartbeat=()=>{clearTimeout(watchdog);watchdog=setTimeout(timeout,23000)}
 window.addEventListener('offline',offline)
 try{
  if(!navigator.onLine)throw new TypeError()
  if(stream)heartbeat()
  const response=await fetch(stream?'/chat/stream':'/chat',{
   method:'POST',headers:headers(),signal,body:JSON.stringify(body)
  })
  check(response)
  if(!stream)return await response.json()
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer=''
  while(true){
   const {done,value}=await reader.read()
   if(done)throw Error('Соединение прервано до получения ответа. Проверьте историю диалога.')
   heartbeat()
   buffer+=value
   const frames=buffer.split('\n\n')
   buffer=frames.pop()
   for(const frame of frames){
    const [event,data]=frame.split('\n')
    const obj=JSON.parse(data.slice(6))
    if(event==='event: progress')onProgress(stages[obj.stage]||'Жду ответа сервера…')
    if(event==='event: interrupted')throw Error('Ответ прерван. Проверьте историю диалога перед повтором.')
    if(event==='event: delta')onText(obj.text)
    if(event==='event: final')return obj
   }
  }
 }catch(error){
  throw signal.aborted?signal.reason:error
 }finally{
  window.removeEventListener('offline',offline)
  clearTimeout(deadline)
  clearTimeout(watchdog)
 }
}
